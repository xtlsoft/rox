//! Persistent-cache replay of blocks that contain SVE/SME helper calls.
//!
//! A helper-call block is position independent in the same way as any other T1 block: the
//! instruction's raw word and PC are immediates, and the trampoline is read from the per
//! invocation CallFrame instead of being baked into the code. This test trains a mixed
//! SVE+SME loop (a native PTRUE/ST1, a helper DUP, and SMSTART/SMSTOP), saves the cache file,
//! replays it into a fresh translator and cache, and checks that the warm run translates **zero**
//! blocks while producing the same architectural state and memory image.

use std::collections::HashMap;
use std::path::PathBuf;

use rox_a64::{Persona, SveSize};
use rox_aot::{GuestIdentity, ImageIdentity};
use rox_cache::Cache;
use rox_mem::{GuestAddr, MemError, MemErrorKind, Memory};
use rox_state::CpuState;
use rox_t1::{T1, T1Config, TranslatedBlock};

const PERSONA: Persona = Persona::MAX;
const CODE_OFF: usize = 0x1000;
const DATA_OFF: usize = 0x8000;
const MEM_SIZE: usize = 0x2_0000;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

fn st1w_word(pg: u32, rn: u32, zt: u32) -> u32 {
    (0xA540 << 16) | 0x4000_0000 | 0xE000 | (pg << 10) | (rn << 5) | zt
}

/// SMSTART/SMSTOP with the SM and ZA field selection.
fn smvcr_word(sm: bool, za: bool, start: bool) -> u32 {
    let field = u32::from(sm) | (u32::from(za) << 1);
    0xD503_4000 | (field << 9) | (u32::from(start) << 8) | 0x7F
}

/// smstart sm, za / ptrue p0.s, all / dup z0.s, w2 / st1w [x1], p0, z0 /
/// add x0, #1 / cmp x0, #4 / b.ne 0 / smstop sm, za / svc.
fn loop_words() -> Vec<u32> {
    vec![
        smvcr_word(true, true, true),
        ptrue_word(SveSize::S, 0, 0b11111),
        dup_word(SveSize::S, 0, 2),
        st1w_word(0, 1, 0),
        0x9100_0400,
        0xF100_101F, // cmp x0, #4
        0x54FF_FF41, // b.ne 0
        smvcr_word(true, true, false),
        0xD400_0001,
    ]
}

/// Identity-mapped guest memory (the JIT dereferences guest addresses directly).
struct GuestMem {
    bytes: Vec<u8>,
    base: u64,
}

impl GuestMem {
    fn new() -> GuestMem {
        let bytes = vec![0u8; MEM_SIZE];
        let base = bytes.as_ptr() as u64;
        GuestMem { bytes, base }
    }

    fn install_words(&mut self, offset: usize, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            let at = offset + index * 4;
            self.bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    fn install_bytes(&mut self, offset: usize, data: &[u8]) {
        self.bytes[offset..offset + data.len()].copy_from_slice(data);
    }

    fn offset_of(&self, addr: GuestAddr, len: usize) -> Result<usize, MemError> {
        let start = addr
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = start
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::Unmapped))?;
        if end > self.bytes.len() {
            return Err(MemError::new(addr, MemErrorKind::Unmapped));
        }
        Ok(start)
    }
}

impl Memory for GuestMem {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        let start = self.offset_of(addr, buf.len())?;
        buf.copy_from_slice(&self.bytes[start..start + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        let start = self.offset_of(addr, buf.len())?;
        self.bytes[start..start + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

fn config() -> T1Config {
    T1Config {
        helper_memory: true,
        ..T1Config::default()
    }
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = base + DATA_OFF as u64;
    state.x[2] = 0x0102_0304_0506_0708;
    state.pc = base + CODE_OFF as u64;
    state
}

fn data_image() -> Vec<u8> {
    (0..0x200).map(|i| (i as u8).wrapping_mul(11)).collect()
}

struct Run {
    state: CpuState,
    mem: Vec<u8>,
    compiled: usize,
    helper_sites: u64,
    native_sites: u64,
}

/// Compile on demand and run to the SVC: the dispatcher shape the CLI uses.
fn run(jit: &mut T1, cache: &mut Cache, mem: &mut GuestMem, seed: &dyn Fn(u64) -> CpuState) -> Run {
    let mut state = seed(mem.base);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(cache, &state, mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("compile at {pc:#x}: {error}"));
                compiled += 1;
                assert!(compiled < 100, "the run did not stop");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, mem)
            .unwrap_or_else(|error| panic!("run at {pc:#x}: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    let stats = jit.stats();
    Run {
        state,
        mem: mem.bytes.clone(),
        compiled,
        helper_sites: stats.helper_sites,
        native_sites: stats.native_sve_sites,
    }
}

fn guest_identity(mem: &GuestMem) -> GuestIdentity {
    // The format requires page-aligned map bounds, so describe the pages that contain the
    // identity-mapped test buffer rather than the buffer itself.
    let start = mem.base & !0xfff;
    let end = (mem.base + MEM_SIZE as u64 + 0xfff) & !0xfff;
    GuestIdentity {
        hash: 0x5EED,
        bias: 0,
        entry: mem.base + CODE_OFF as u64,
        map_start: start,
        map_end: end,
    }
}

/// The main image record for the test guest.
fn guest_images(mem: &GuestMem) -> Vec<ImageIdentity> {
    vec![rox_aot::identity_of(guest_identity(mem))]
}

fn cache_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-aot-helper-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    dir.join("cache.roxaot")
}

#[test]
fn helper_blocks_persist_and_replay_with_zero_translations() {
    let words = loop_words();
    let data = data_image();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);
    let initial = mem.bytes.clone();

    let cache_base = 0x6A00_0000u64;
    let capacity = 1usize << 16;
    let mut cache = Cache::new_at(cache_base - capacity as u64, capacity).expect("code cache");
    let mut jit = T1::new(config());
    let trained = run(&mut jit, &mut cache, &mut mem, &|base| seed(base));
    assert!(
        trained.helper_sites >= 2,
        "SMSTART and SMSTOP are helper sites (DUP is native), got {}",
        trained.helper_sites
    );
    assert!(
        trained.native_sites >= 2,
        "PTRUE and ST1 are native sites, got {}",
        trained.native_sites
    );
    assert_eq!(trained.state.x[0], 4, "the loop ran four times");
    assert_eq!(trained.compiled, 2, "the loop block and the tail block");
    assert!(
        trained.mem[DATA_OFF..DATA_OFF + 4 * 8]
            .chunks_exact(4)
            .all(|lane| lane == 0x0506_0708u32.to_le_bytes()),
        "ST1 wrote the DUP broadcast to guest memory"
    );

    // The image is exactly what a persistent file carries; the trampoline is not in it.
    let image = jit.cache_image(&cache).expect("export the cache image");
    assert_eq!(image.blocks.len(), 2);

    let path = cache_path("replay");
    let saved = rox_aot::save_file(
        &path,
        &jit,
        &cache,
        PERSONA,
        guest_identity(&mem),
        &guest_images(&mem),
    )
    .expect("save the cache file");
    assert_eq!(saved.blocks, 2);
    assert!(path.is_file());
    drop(cache);
    drop(jit);

    // Warm replay: a fresh translator and cache, then the file's blocks at their offsets.
    let mut cache =
        Cache::new_at(cache_base - capacity as u64, capacity).expect("reopen the cache");
    let mut jit = T1::new(config());
    let file = rox_aot::load_file(&path).expect("load the cache file");
    file.check_compatible(&jit, PERSONA, guest_identity(&mem), &cache)
        .expect("the file matches this run");
    let blocks = file.import(&mut jit, &mut cache).expect("import");
    assert_eq!(blocks.len(), 2, "both blocks were imported");
    assert_eq!(
        jit.cache_image(&cache).expect("re-export"),
        image,
        "the replayed bytes are the trained bytes (frame-relative trampoline)"
    );

    mem.bytes.copy_from_slice(&initial);
    let mut replayed: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in &blocks {
        replayed.insert(block.guest_pc, *block);
    }
    let mut state = seed(mem.base);
    let mut compiles = 0usize;
    loop {
        let pc = state.pc;
        let block = match replayed.get(&pc) {
            Some(block) => *block,
            None => {
                compiles += 1;
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("replay compile at {pc:#x}: {error}"));
                replayed.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .unwrap_or_else(|error| panic!("replay run at {pc:#x}: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(compiles, 0, "a warm replay must translate zero blocks");
    let stats = jit.stats();
    assert_eq!(stats.blocks, 0, "the translator compiled nothing");

    for reg in 0..31 {
        assert_eq!(state.x[reg], trained.state.x[reg], "x{reg} differs");
    }
    assert_eq!(state.sp, trained.state.sp);
    assert_eq!(state.pc, trained.state.pc);
    assert_eq!(state.nzcv, trained.state.nzcv);
    assert_eq!(state.z, trained.state.z, "Z registers differ");
    assert_eq!(state.p, trained.state.p, "predicates differ");
    assert_eq!(state.ffr, trained.state.ffr);
    assert_eq!(state.svcr, trained.state.svcr, "SVCR differs");
    assert_eq!(state.za, trained.state.za, "ZA differs");
    assert_eq!(mem.bytes, trained.mem, "guest memory differs after replay");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// A cache trained with the native templates cannot be loaded with native_sve off: the bytes
/// differ and the configuration fingerprint is part of the header.
#[test]
fn native_sve_is_part_of_the_cache_fingerprint() {
    let words = loop_words();
    let data = data_image();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);

    let cache_base = 0x6A20_0000u64;
    let capacity = 1usize << 16;
    let mut cache = Cache::new_at(cache_base - capacity as u64, capacity).expect("code cache");
    let mut jit = T1::new(config());
    let _ = run(&mut jit, &mut cache, &mut mem, &|base| seed(base));
    let path = cache_path("fingerprint");
    rox_aot::save_file(
        &path,
        &jit,
        &cache,
        PERSONA,
        guest_identity(&mem),
        &guest_images(&mem),
    )
    .expect("save");
    drop(cache);
    drop(jit);

    let cache = Cache::new_at(cache_base - capacity as u64, capacity).expect("reopen");
    let mut other = config();
    other.native_sve = false;
    let jit = T1::new(other);
    let file = rox_aot::load_file(&path).expect("load");
    let error = file
        .check_compatible(&jit, PERSONA, guest_identity(&mem), &cache)
        .expect_err("a different native_sve is a different code generator");
    assert!(matches!(error, rox_aot::AotError::ConfigMismatch { .. }));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
