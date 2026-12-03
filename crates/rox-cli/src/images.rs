//! Live image tracking for the persistent cache.
//!
//! A dynamic glibc program maps its shared libraries itself: the guest's ld-linux opens each
//! object and issues \`mmap\` through rox's syscall layer. The cache needs to know which file
//! ended up at which address with which span, both to name every block's image when it is
//! dumped and to validate a deferred image when the guest first enters it. This module learns
//! that from the syscalls: just before an \`mmap\` of a file descriptor it resolves the descriptor
//! through \`/proc/self/fd\`, hashes the file and parses its program headers, and just after the
//! mapping it inverts the segment geometry to the load bias.
//!
//! The main executable and the program interpreter never go through a guest \`mmap\`: rox's own
//! loader maps them before the run starts, so they are seeded from the loader's result.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rox_aot::{ElfImage, ImageIdentity, fnv1a};
use rox_linux_user::FdTable;

/// \`MAP_ANONYMOUS\` in the guest's \`mmap\` flags.
const MAP_ANONYMOUS: i32 = 0x20;

/// How an image's identity hash is computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Hashing {
    /// No persistent cache: nothing is tracked.
    Off,
    /// FNV-1a of the whole file (`rox aot`).
    Content,
    /// The file's stat identity (the transparent code cache, `xcache.rs`).
    Stat,
}

impl Hashing {
    /// The identity hash of the file at `path` with contents `bytes`; 0 is "unidentified".
    pub(crate) fn of(self, path: &Path, bytes: &[u8]) -> u64 {
        match self {
            Hashing::Off => 0,
            Hashing::Content => fnv1a(bytes),
            Hashing::Stat => crate::xcache::stat_identity(path),
        }
    }
}

/// The live image list as the translator's side reads it (the parallel runtime publishes
/// deferred cache images under the translator lock, while the tracker itself is guarded by
/// the process lock).
pub(crate) type SharedImages = Arc<Mutex<Live>>;

/// The live image list, with the `execve` it describes.
pub(crate) struct Live {
    /// [EXECS] when the list was last rebuilt: a list from before the latest `execve`
    /// describes a program that is gone.
    execs: u64,
    images: Vec<ImageIdentity>,
}

impl Live {
    /// The images, unless an `execve` replaced the program since the tracker last heard.
    pub(crate) fn current(&self) -> Option<&[ImageIdentity]> {
        (self.execs == EXECS.load(Ordering::Relaxed)).then_some(&self.images[..])
    }
}

/// Successful `execve`s of this process (inherited across `fork`).
static EXECS: AtomicU64 = AtomicU64::new(0);

/// An `execve` replaced the address space.
pub(crate) fn note_exec() {
    EXECS.fetch_add(1, Ordering::Relaxed);
}

/// One ELF file as the tracker saw it.
#[derive(Clone)]
struct ImageFile {
    /// The identity hash ([Hashing]).
    hash: u64,
    /// Program-header geometry.
    elf: ElfImage,
}

/// A file-backed \`mmap\` between the before and after halves of one syscall.
struct MmapIntent {
    offset: u64,
    path: PathBuf,
    file: ImageFile,
}

/// The images a run has mapped, in mapping order, main executable first.
pub(crate) struct ImageTracker {
    images: Vec<ImageIdentity>,
    files: BTreeMap<PathBuf, Option<ImageFile>>,
    intent: Option<MmapIntent>,
    /// How images are identified; [Hashing::Off] tracks nothing.
    hash: Hashing,
    /// A copy of `images` for readers that do not hold the tracker.
    mirror: SharedImages,
}

impl ImageTracker {
    /// Start from the images rox's loader has already mapped (main and interpreter).
    pub(crate) fn new(images: Vec<ImageIdentity>, hash: Hashing) -> ImageTracker {
        ImageTracker {
            mirror: Arc::new(Mutex::new(Live {
                execs: EXECS.load(Ordering::Relaxed),
                images: images.clone(),
            })),
            images,
            files: BTreeMap::new(),
            intent: None,
            hash,
        }
    }

    /// The shared copy of the image list.
    pub(crate) fn shared(&self) -> SharedImages {
        self.mirror.clone()
    }

    /// How this tracker identifies images.
    pub(crate) fn hashing(&self) -> Hashing {
        self.hash
    }

    /// An `execve` replaced the address space ([note_exec] counted it): start over from the
    /// new program's images.
    pub(crate) fn exec_reset(&mut self, images: Vec<ImageIdentity>) {
        self.images = images;
        self.files.clear();
        self.intent = None;
        self.publish();
    }

    /// Bring the shared copy up to date.
    fn publish(&self) {
        let mut live = self.mirror.lock().unwrap_or_else(|e| e.into_inner());
        live.execs = EXECS.load(Ordering::Relaxed);
        live.images = self.images.clone();
    }

    /// The images seen so far.
    pub(crate) fn images(&self) -> &[ImageIdentity] {
        &self.images
    }

    /// Resolve the file behind an \`mmap\` of \`fd\`, before the syscall runs.
    ///
    /// The descriptor is resolved now because the guest frequently closes it right after mapping
    /// the object. A non-file or non-ELF descriptor simply records nothing: the cache then has no
    /// identity for that mapping and its blocks stay out of the image table.
    pub(crate) fn before_mmap(&mut self, fds: &FdTable, fd: i64, offset: u64, flags: i32) {
        self.intent = None;
        // Identities are only consumed by the persistent cache (validating a deferred image
        // and naming blocks in a dump), and a run without one never reads them: skip the
        // descriptor resolution and the whole-file read.
        if self.hash == Hashing::Off {
            return;
        }
        if fd < 0 || fd > i64::from(i32::MAX) || flags & MAP_ANONYMOUS != 0 {
            return;
        }
        let Some(host_fd) = fds.get(fd as i32) else {
            return;
        };
        let Ok(target) = std::fs::read_link(format!("/proc/self/fd/{host_fd}")) else {
            return;
        };
        let path = target;
        if !path.is_absolute() {
            return;
        }
        let Some(file) = self.load(&path) else {
            return;
        };
        self.intent = Some(MmapIntent { offset, path, file });
    }

    /// Record the mapping the kernel just created at \`addr\`.
    pub(crate) fn after_mmap(&mut self, addr: u64) {
        let Some(intent) = self.intent.take() else {
            return;
        };
        let Some(bias) = intent.file.elf.bias_at(intent.offset, addr) else {
            return;
        };
        let Some((map_start, map_end)) = intent.file.elf.span(bias) else {
            return;
        };
        let identity = ImageIdentity {
            hash: intent.file.hash,
            bias,
            entry: intent.file.elf.entry_at(bias),
            map_start,
            map_end,
            name: file_name(&intent.path),
            path: Some(intent.path.to_string_lossy().into_owned()),
        };
        // A later mapping of the same file at the same place is the same image: ld.so maps
        // several segments of one object, and each mapping recomputes the same identity.
        if self.images.iter().any(|image| image.same_layout(&identity)) {
            return;
        }
        // A fresh mapping at a span that already describes a vanished image replaces it, so a
        // \`dlclose\`/\`dlopen\` cycle cannot leave two contradictory records for one address.
        self.images.retain(|image| {
            !(image.bias == identity.bias
                && image.map_start == identity.map_start
                && image.map_end == identity.map_end)
        });
        self.images.push(identity);
        self.publish();
    }

    /// Read, hash and parse one file, once per run.
    fn load(&mut self, path: &Path) -> Option<ImageFile> {
        if let Some(cached) = self.files.get(path) {
            return cached.clone();
        }
        let file = rox_linux_user::FileBytes::read(path)
            .ok()
            .and_then(|bytes| {
                let elf = ElfImage::parse(&bytes)?;
                Some(ImageFile {
                    hash: self.hash.of(path, &bytes),
                    elf,
                })
            });
        self.files.insert(path.to_path_buf(), file.clone());
        file
    }
}

/// Display name of an image: its file name, or the whole path when there is none.
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}
