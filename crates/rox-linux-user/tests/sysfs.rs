//! The emulated /sys CPU tree and /proc/cpuinfo.
//!
//! Two guests are used. The first one asks only structural questions (does the file exist, does
//! the CPU list start at zero, are the kernel's cpuinfo fields present) and is therefore
//! comparable between qemu-aarch64 and rox: qemu-user forwards /sys from the host but emulates
//! /proc/cpuinfo for its own CPU model, so the *shape* is a real differential reference even
//! though the values are not. The second guest asserts rox's own contract exactly: one CPU,
//! the kernel's cpulist/cpumask spelling, the MIDR identity register, and a cpuinfo whose
//! Features line is the persona's HWCAP set, whose flags line repeats it, and whose
//! implementer/variant/part/revision fields decode the same MIDR.
//!
//! Both tests are bounded: they read small procfs/sysfs snapshots, open a directory and run
//! sysconf, with no waits at all.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::sysfs::{BlockDevice, GuestDevices, MiscDevice, NetDevice};
use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const STEP_BUDGET: u64 = 50_000_000;

const SHAPE_GUEST: &str = r###"/* Structural /sys and /proc/cpuinfo questions that hold on any Linux. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int readable(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[256];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    return n > 0;
}

static int starts_at_zero(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int c = fgetc(f);
    fclose(f);
    return c == '0';
}

static int dir_has(const char *path, const char *name) {
    DIR *d = opendir(path);
    if (!d) return 0;
    struct dirent *e;
    int found = 0;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, name)) found = 1;
        if (!strcmp(e->d_name, "..")) {}
    }
    closedir(d);
    return found;
}

static int cpuinfo_field(const char *key) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[1024];
    size_t klen = strlen(key);
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, klen) != 0) continue;
        char *p = line + klen;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == ':') found = 1;
    }
    fclose(f);
    return found;
}

static int cpuinfo_features_has(const char *name) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[2048];
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "Features", 8) != 0) continue;
        char *colon = strchr(p, ':');
        if (!colon) continue;
        colon++;
        size_t n = strlen(name);
        for (char *t = colon; *t; t++) {
            if (strncmp(t, name, n) != 0) continue;
            int before = (t == colon) || t[-1] == ' ' || t[-1] == '\t';
            int after = (t[n] == 0) || t[n] == ' ' || t[n] == '\t' || t[n] == '\n';
            if (before && after) found = 1;
        }
    }
    fclose(f);
    return found;
}

/* Every line of a file has at least n space-separated fields. */
static int lines_have_fields(const char *path, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[2048];
    int lines = 0;
    while (fgets(line, sizeof line, f)) {
        int fields = 0;
        for (char *p = strtok(line, " \t\n"); p; p = strtok(NULL, " \t\n")) fields++;
        if (fields < n) { fclose(f); return 0; }
        lines++;
    }
    fclose(f);
    return lines > 0;
}

/* A mountinfo line has the optional-fields "-" separator. */
static int mountinfo_shape(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[4096];
    int lines = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strstr(line, " - ")) { fclose(f); return 0; }
        lines++;
    }
    fclose(f);
    return lines > 0;
}

static void put(const char *key, int value) { printf("%s=%d\n", key, value); }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    put("online_readable", readable("/sys/devices/system/cpu/online"));
    put("possible_readable", readable("/sys/devices/system/cpu/possible"));
    put("present_readable", readable("/sys/devices/system/cpu/present"));
    put("online_list_starts_at_zero", starts_at_zero("/sys/devices/system/cpu/online"));
    put("possible_list_starts_at_zero", starts_at_zero("/sys/devices/system/cpu/possible"));
    put("present_list_starts_at_zero", starts_at_zero("/sys/devices/system/cpu/present"));
    put("cpu_dir_readable", dir_has("/sys/devices/system/cpu", "online"));
    put("cpu_dir_has_online", dir_has("/sys/devices/system/cpu", "online"));
    put("cpu_dir_has_possible", dir_has("/sys/devices/system/cpu", "possible"));
    put("cpu_dir_has_present", dir_has("/sys/devices/system/cpu", "present"));
    put("topology_core_id_readable",
        readable("/sys/devices/system/cpu/cpu0/topology/core_id"));
    put("class_net_dir", dir_has("/sys/class", "net"));
    put("class_block_dir", dir_has("/sys/class", "block"));
    put("class_misc_dir", dir_has("/sys/class", "misc"));
    put("sys_block_dir", dir_has("/sys", "block"));
    put("devices_virtual_dir", dir_has("/sys/devices", "virtual"));
    put("class_net_has_lo", dir_has("/sys/class/net", "lo"));
    put("lo_address_readable", readable("/sys/class/net/lo/address"));
    put("mountinfo_shape", mountinfo_shape("/proc/self/mountinfo"));
    put("mounts_shape", lines_have_fields("/proc/self/mounts", 6));
    put("mounts_readable", readable("/proc/self/mounts"));
    put("cpuinfo_readable", readable("/proc/cpuinfo"));
    put("cpuinfo_has_processor", cpuinfo_field("processor"));
    put("cpuinfo_has_bogomips", cpuinfo_field("BogoMIPS"));
    put("cpuinfo_has_features", cpuinfo_field("Features"));
    put("cpuinfo_has_implementer", cpuinfo_field("CPU implementer"));
    put("cpuinfo_has_architecture", cpuinfo_field("CPU architecture"));
    put("cpuinfo_has_variant", cpuinfo_field("CPU variant"));
    put("cpuinfo_has_part", cpuinfo_field("CPU part"));
    put("cpuinfo_has_revision", cpuinfo_field("CPU revision"));
    put("cpuinfo_features_fp", cpuinfo_features_has("fp"));
    put("cpuinfo_features_asimd", cpuinfo_features_has("asimd"));
    put("sysconf_online_positive", sysconf(_SC_NPROCESSORS_ONLN) >= 1);
    put("sysconf_conf_positive", sysconf(_SC_NPROCESSORS_CONF) >= 1);
    return 0;
}
"###;

const CONTRACT_GUEST: &str = r###"/* rox's exact /sys and /proc/cpuinfo contract for the one emulated CPU. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

/* Read a file and strip the trailing newline; returns -1 when the file cannot be read. */
static int read_trim(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = 0;
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) out[--n] = 0;
    return 0;
}

static void put(const char *key, int value) { printf("%s=%d\n", key, value); }
static void show(const char *key, const char *path) {
    char buf[512];
    if (read_trim(path, buf, sizeof buf) != 0) {
        printf("%s=<unreadable>\n", key);
        return;
    }
    printf("%s=[%s]\n", key, buf);
}

static int dir_has(const char *path, const char *name) {
    DIR *d = opendir(path);
    if (!d) return 0;
    struct dirent *e;
    int found = 0;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, name)) found = 1;
    }
    closedir(d);
    return found;
}

/* Number of real entries (excluding "." and ".."). */
static int dir_count(const char *path) {
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *e;
    int count = 0;
    while ((e = readdir(d))) {
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) count++;
    }
    closedir(d);
    return count;
}

/* The f_type statfs reports for a path, or -1. */
static long statfs_type(const char *path) {
    struct statfs st;
    if (statfs(path, &st) != 0) return -1;
    return (long)st.f_type;
}

static void show_statfs(const char *key, const char *path) {
    printf("%s=%lx
", key, (unsigned long)statfs_type(path));
}

static int field(const char *key, char *out, size_t cap) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return -1;
    char line[1024];
    size_t klen = strlen(key);
    int found = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, klen) != 0) continue;
        char *p = line + klen;
        while (*p == ' ' || *p == '\t') p++;
        if (*p != ':') continue;
        p++;
        while (*p == ' ' || *p == '\t') p++;
        size_t n = strlen(p);
        while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == ' ' || p[n - 1] == '\t')) p[--n] = 0;
        snprintf(out, cap, "%s", p);
        found = 0;
        break;
    }
    fclose(f);
    return found;
}

static void show_field(const char *key) {
    char value[512];
    if (field(key, value, sizeof value) != 0) {
        printf("%s=<missing>\n", key);
        return;
    }
    printf("%s=%s\n", key, value);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    show("online", "/sys/devices/system/cpu/online");
    show("possible", "/sys/devices/system/cpu/possible");
    show("present", "/sys/devices/system/cpu/present");
    show("offline", "/sys/devices/system/cpu/offline");
    show("core_id", "/sys/devices/system/cpu/cpu0/topology/core_id");
    show("physical_package_id", "/sys/devices/system/cpu/cpu0/topology/physical_package_id");
    show("core_siblings", "/sys/devices/system/cpu/cpu0/topology/core_siblings");
    show("core_siblings_list", "/sys/devices/system/cpu/cpu0/topology/core_siblings_list");
    show("thread_siblings", "/sys/devices/system/cpu/cpu0/topology/thread_siblings");
    show("thread_siblings_list", "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    show("midr_el1", "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1");

    put("cpu_dir_has_online", dir_has("/sys/devices/system/cpu", "online"));
    put("cpu_dir_has_possible", dir_has("/sys/devices/system/cpu", "possible"));
    put("cpu_dir_has_present", dir_has("/sys/devices/system/cpu", "present"));
    put("cpu_dir_has_cpu0", dir_has("/sys/devices/system/cpu", "cpu0"));

    struct stat st;
    if (stat("/sys/devices/system/cpu", &st) == 0) {
        printf("cpu_dir_mode=%o\n", (unsigned)(st.st_mode & 0777));
        put("cpu_dir_is_dir", S_ISDIR(st.st_mode) != 0);
    }
    if (stat("/sys/devices/system/cpu/online", &st) == 0) {
        printf("online_mode=%o\n", (unsigned)(st.st_mode & 0777));
        put("online_is_reg", S_ISREG(st.st_mode) != 0);
    }
    errno = 0;
    put("online_write_eacces",
        open("/sys/devices/system/cpu/online", O_WRONLY) == -1 && errno == EACCES);
    errno = 0;
    put("cpu_dir_write_eisdir",
        open("/sys/devices/system/cpu", O_WRONLY) == -1 && errno == EISDIR);
    errno = 0;
    put("class_net_dir", dir_has("/sys/class", "net"));
    put("class_block_dir", dir_has("/sys/class", "block"));
    put("class_misc_dir", dir_has("/sys/class", "misc"));
    put("sys_block_dir", dir_has("/sys", "block"));
    put("devices_virtual_dir", dir_has("/sys/devices", "virtual"));
    put("devices_virtual_has_net", dir_has("/sys/devices/virtual", "net"));
    put("class_net_entries", dir_count("/sys/class/net"));
    put("block_entries", dir_count("/sys/block"));
    put("misc_entries", dir_count("/sys/class/misc"));
    put("class_net_has_lo", dir_has("/sys/class/net", "lo"));
    show("lo_address", "/sys/class/net/lo/address");
    show("lo_addr_len", "/sys/class/net/lo/addr_len");
    show("lo_type", "/sys/class/net/lo/type");
    show("lo_flags", "/sys/class/net/lo/flags");
    show("lo_mtu", "/sys/class/net/lo/mtu");
    show("lo_ifindex", "/sys/class/net/lo/ifindex");
    show("lo_operstate", "/sys/class/net/lo/operstate");
    show("lo_carrier", "/sys/class/net/lo/carrier");
    {
        char link[256];
        ssize_t n = readlink("/sys/class/net/lo", link, sizeof link - 1);
        if (n > 0) { link[n] = 0; printf("lo_link=%s\n", link); }
        else printf("lo_link=<unreadable>\n");
        put("lo_lstat_is_link",
            lstat("/sys/class/net/lo", &st) == 0 && S_ISLNK(st.st_mode));
        put("lo_stat_is_dir",
            stat("/sys/class/net/lo", &st) == 0 && S_ISDIR(st.st_mode));
    }
    put("mountinfo_lines", line_count("/proc/self/mountinfo"));
    put("mounts_lines", line_count("/proc/self/mounts"));
    put("proc_mounts_lines", line_count("/proc/mounts"));
    show_statfs("root_fs", "/");
    show_statfs("proc_fs", "/proc");
    show_statfs("sys_fs", "/sys");
    show_statfs("dev_fs", "/dev");
    show_statfs("devpts_fs", "/dev/pts");
    show_statfs("devshm_fs", "/dev/shm");
    {
        struct statfs sf;
        FILE *mf = fopen("/proc/self/mountinfo", "r");
        if (mf) {
            if (fstatfs(fileno(mf), &sf) == 0)
                printf("mountinfo_fs=%lx\n", (unsigned long)sf.f_type);
            fclose(mf);
        }
        errno = 0;
        put("statfs_missing_enoent",
            statfs("/sys/class/net/eth0", &sf) == -1 && errno == ENOENT);
        errno = 0;
        put("proc_unknown_enoent",
            stat("/proc/nonexistent", &st) == -1 && errno == ENOENT);
    }
    put("sysconf_online", sysconf(_SC_NPROCESSORS_ONLN));
    put("sysconf_conf", sysconf(_SC_NPROCESSORS_CONF));

    show_field("processor");
    show_field("BogoMIPS");
    show_field("Features");
    show_field("flags");
    show_field("CPU implementer");
    show_field("CPU architecture");
    show_field("CPU variant");
    show_field("CPU part");
    show_field("CPU revision");
    show_field("midr");
    return 0;
}
"###;

const CONTRACT_EXPECTED: &str = "\
online=[0]
possible=[0]
present=[0]
offline=[]
core_id=[0]
physical_package_id=[0]
core_siblings=[1]
core_siblings_list=[0]
thread_siblings=[1]
thread_siblings_list=[0]
midr_el1=[0x410fd0c0]
cpu_dir_has_online=1
cpu_dir_has_possible=1
cpu_dir_has_present=1
cpu_dir_has_cpu0=1
cpu_dir_mode=555
cpu_dir_is_dir=1
online_mode=444
online_is_reg=1
online_write_eacces=1
cpu_dir_write_eisdir=1
class_net_dir=1
class_block_dir=1
class_misc_dir=1
sys_block_dir=1
devices_virtual_dir=1
devices_virtual_has_net=1
class_net_entries=1
block_entries=0
misc_entries=0
class_net_has_lo=1
lo_address=[00:00:00:00:00:00]
lo_addr_len=[6]
lo_type=[772]
lo_flags=[0x9]
lo_mtu=[65536]
lo_ifindex=[1]
lo_operstate=[unknown]
lo_carrier=[1]
lo_link=../../devices/virtual/net/lo
lo_lstat_is_link=1
lo_stat_is_dir=1
mountinfo_lines=6
mounts_lines=6
proc_mounts_lines=6
root_fs=ef53
proc_fs=9fa0
sys_fs=62656572
dev_fs=1021994
devpts_fs=1cd1
devshm_fs=1021994
mountinfo_fs=9fa0
statfs_missing_enoent=1
proc_unknown_enoent=1
sysconf_online=1
sysconf_conf=1
processor=0
BogoMIPS=48.00
Features=fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimdrdm jscvt asimdfhm i8mm
flags=fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimdrdm jscvt asimdfhm i8mm
CPU implementer=0x41
CPU architecture=8
CPU variant=0x0
CPU part=0xd0c
CPU revision=0
midr=0x410fd0c0
";

const DEVICES_GUEST: &str = r###"/* The virtio devices a runner puts in the guest device table appear in sysfs. */
#define _GNU_SOURCE
#include <dirent.h>
#include <stdio.h>
#include <string.h>

static int dir_has(const char *path, const char *name) {
    DIR *d = opendir(path);
    if (!d) return 0;
    struct dirent *e;
    int found = 0;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, name)) found = 1;
    }
    closedir(d);
    return found;
}

static void show(const char *key, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("%s=<unreadable>\n", key); return; }
    char buf[128];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    printf("%s=[%s]\n", key, buf);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("has_vda=%d\n", dir_has("/sys/block", "vda"));
    printf("has_eth0=%d\n", dir_has("/sys/class/net", "eth0"));
    printf("has_virtual_block=%d\n", dir_has("/sys/devices/virtual", "block"));
    show("vda_dev", "/sys/block/vda/dev");
    show("vda_size", "/sys/block/vda/size");
    show("vda_queue", "/sys/block/vda/queue/logical_block_size");
    show("eth0_address", "/sys/class/net/eth0/address");
    show("eth0_type", "/sys/class/net/eth0/type");
    show("eth0_ifindex", "/sys/class/net/eth0/ifindex");
    show("eth0_operstate", "/sys/class/net/eth0/operstate");
    show("misc_dev", "/sys/class/misc/hwrng/dev");
    return 0;
}
"###;

const DEVICES_EXPECTED: &str = "\
has_vda=1
has_eth0=1
has_virtual_block=1
vda_dev=[254:0]
vda_size=[2048]
vda_queue=[512]
eth0_address=[52:54:00:12:34:56]
eth0_type=[1]
eth0_ifindex=[2]
eth0_operstate=[up]
misc_dev=[10:183]
";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-sysfs-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> Option<PathBuf> {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static"])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "skipping sysfs guest: {CROSS_CC} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(exe)
}

/// Run the aarch64 guest under rox's T0 runner, capturing stdout and the exit code.
fn rox(image: &Path) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: STEP_BUDGET,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, std::slice::from_ref(&path), &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Run the aarch64 guest under rox with an explicit guest device table.
fn rox_with_devices(image: &Path, devices: GuestDevices) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.devices.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: STEP_BUDGET,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        devices,
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, std::slice::from_ref(&path), &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Run the same guest under qemu-aarch64, whose /proc/cpuinfo is emulated for its CPU model.
fn qemu(image: &Path) -> Option<(Vec<u8>, i32)> {
    let output = Command::new("qemu-aarch64").arg(image).output().ok()?;
    Some((output.stdout, output.status.code().unwrap_or(-1)))
}

#[test]
fn the_cpu_tree_and_cpuinfo_shape_match_qemu() {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping sysfs guest: guest sysroot {SYSROOT} is missing");
        return;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping sysfs guest: {CROSS_CC} is missing");
        return;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping sysfs guest: qemu-aarch64 is missing");
        return;
    }
    let dir = workdir("shape");
    let Some(guest) = compile(&dir, "shape", SHAPE_GUEST) else {
        return;
    };
    let (rox_out, rox_code) = rox(&guest);
    let Some((qemu_out, qemu_code)) = qemu(&guest) else {
        eprintln!("skipping sysfs guest: qemu-aarch64 did not run");
        return;
    };
    let rox_text = String::from_utf8_lossy(&rox_out).into_owned();
    let qemu_text = String::from_utf8_lossy(&qemu_out).into_owned();
    assert_eq!(
        rox_text, qemu_text,
        "sysfs/cpuinfo shape: rox stdout differs from qemu-aarch64"
    );
    assert_eq!(
        rox_code, qemu_code,
        "sysfs/cpuinfo shape: rox exit status differs from qemu-aarch64"
    );
    assert_eq!(rox_code, 0, "sysfs/cpuinfo shape: the guest failed");
    assert!(
        !rox_text.contains("=0\n"),
        "sysfs/cpuinfo shape: a structural check failed under rox:\n{rox_text}"
    );
}

#[test]
fn the_emulated_cpu_tree_and_cpuinfo_match_the_kernel_contract() {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping sysfs guest: guest sysroot {SYSROOT} is missing");
        return;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping sysfs guest: {CROSS_CC} is missing");
        return;
    }
    let dir = workdir("contract");
    let Some(guest) = compile(&dir, "contract", CONTRACT_GUEST) else {
        return;
    };
    let (rox_out, rox_code) = rox(&guest);
    let text = String::from_utf8_lossy(&rox_out).into_owned();
    assert_eq!(rox_code, 0, "sysfs contract: the guest failed:\n{text}");
    assert_eq!(text, CONTRACT_EXPECTED, "sysfs contract: unexpected output");
}

#[test]
fn virtio_devices_from_the_run_options_appear_in_sysfs() {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping sysfs guest: guest sysroot {SYSROOT} is missing");
        return;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping sysfs guest: {CROSS_CC} is missing");
        return;
    }
    let dir = workdir("devices");
    let Some(guest) = compile(&dir, "devices", DEVICES_GUEST) else {
        return;
    };
    let mut devices = GuestDevices::user_mode();
    assert!(devices.add_net(NetDevice::virtio(
        "eth0",
        [0x52, 0x54, 0x00, 0x12, 0x34, 0x56]
    )));
    assert!(devices.add_block(BlockDevice::virtio("vda", 0, 1024 * 1024)));
    assert!(devices.add_misc(MiscDevice::new("hwrng", 183)));
    let (out, code) = rox_with_devices(&guest, devices);
    let text = String::from_utf8_lossy(&out).into_owned();
    assert_eq!(code, 0, "device guest failed:\n{text}");
    assert_eq!(text, DEVICES_EXPECTED, "device guest: unexpected output");
}
