//! Loader projection of the command-line personas.
//!
//! A guest learns the advertised feature set from the auxiliary vector and from the ID
//! registers the loader installs. These tests load the same tiny image once per persona and
//! check exactly the bits the CLI promises: SVE (HWCAP 22), SVE2 (HWCAP2 1), SME and its
//! group (HWCAP2 23..30), ASIMD (HWCAP 1), I8MM (HWCAP2 13) and BF16 (HWCAP2 14).  The
//! FEAT_FP8/FPMR group (HWCAP2 48 and 51..56), HWCAP_SVE2P2 (AT_HWCAP 41) and
//! HWCAP2_SVE_B16B16 (HWCAP2 45) follow the SVE2 personas; baseline and sve keep them clear
//! (docs/SVE.md section 6).

use rox_linux_user::loader::{at, persona_named};
use rox_linux_user::{LoadConfig, load_elf_config};

const ENTRY: u64 = 0x40_0000;
const CODE_OFFSET: usize = 0x1000;

/// A minimal ET_EXEC image: one RX PT_LOAD at [0x400000, 0x401000).
///
/// The code is NOP; RET, but the tests only load the image: they never execute it. Keeping the
/// file synthetic makes the projection tests independent of the built guest fixtures.
fn tiny_elf() -> Vec<u8> {
    const EHDR: usize = 64;
    const PHDR: usize = 56;
    let code: [u32; 2] = [0xd503201f, 0xd65f03c0];
    let mut bytes = vec![0u8; CODE_OFFSET + code.len() * 4];
    bytes[0..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2; // ELFCLASS64
    bytes[5] = 1; // ELFDATA2LSB
    bytes[6] = 1; // EV_CURRENT
    bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    bytes[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    bytes[24..32].copy_from_slice(&ENTRY.to_le_bytes());
    bytes[32..40].copy_from_slice(&(EHDR as u64).to_le_bytes()); // e_phoff
    bytes[52..54].copy_from_slice(&(EHDR as u16).to_le_bytes()); // e_ehsize
    bytes[54..56].copy_from_slice(&(PHDR as u16).to_le_bytes()); // e_phentsize
    bytes[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    let ph = EHDR;
    bytes[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    bytes[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    bytes[ph + 8..ph + 16].copy_from_slice(&(CODE_OFFSET as u64).to_le_bytes());
    bytes[ph + 16..ph + 24].copy_from_slice(&ENTRY.to_le_bytes());
    bytes[ph + 24..ph + 32].copy_from_slice(&ENTRY.to_le_bytes());
    bytes[ph + 32..ph + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[ph + 40..ph + 48].copy_from_slice(&0x1000u64.to_le_bytes());
    bytes[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    for (index, word) in code.iter().enumerate() {
        let at = CODE_OFFSET + index * 4;
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn auxv(mem: &impl rox_mem::Memory, mut cursor: u64) -> (u64, u64) {
    let mut hwcap = 0;
    let mut hwcap2 = 0;
    loop {
        let tag = mem.read_u64(cursor).unwrap();
        let value = mem.read_u64(cursor + 8).unwrap();
        match tag {
            at::NULL => break,
            at::HWCAP => hwcap = value,
            at::HWCAP2 => hwcap2 = value,
            _ => {}
        }
        cursor += 16;
    }
    (hwcap, hwcap2)
}

fn load(name: &str) -> (u64, u64, bool) {
    let persona = persona_named(name).unwrap_or_else(|| panic!("unknown persona {name}"));
    let config = LoadConfig {
        persona,
        ..LoadConfig::default()
    };
    let image = load_elf_config(&tiny_elf(), &[], &[], &config).unwrap();
    let (hwcap, hwcap2) = auxv(&image.mem, image.auxv);
    (hwcap, hwcap2, image.state.sme_supported())
}

fn bits(name: &str) -> (bool, bool, bool, bool, bool, bool) {
    let (hwcap, hwcap2, sme_id) = load(name);
    assert_eq!(
        sme_id,
        hwcap2 & (1 << 23) != 0,
        "{name}: the SME ID registers must match HWCAP2_SME"
    );
    (
        hwcap & (1 << 22) != 0,
        hwcap2 & (1 << 1) != 0,
        hwcap2 & (1 << 23) != 0,
        hwcap & (1 << 1) != 0,
        hwcap2 & (1 << 13) != 0,
        hwcap2 & (1 << 14) != 0,
    )
}

#[test]
fn baseline_keeps_sve_sve2_sme_and_bf16_clear() {
    assert_eq!(bits("baseline"), (false, false, false, true, true, false));
}

#[test]
fn sve_advertises_sve1_without_sve2() {
    assert_eq!(bits("sve"), (true, false, false, true, true, false));
}

#[test]
fn sve2_advertises_sve_and_sve2() {
    assert_eq!(bits("sve2"), (true, true, false, true, true, false));
}

#[test]
fn sme_advertises_the_sme2_group_and_the_id_registers() {
    for name in ["sme", "sme2"] {
        let (hwcap, hwcap2, sme_id) = load(name);
        assert_ne!(hwcap & (1 << 22), 0, "SME implies HWCAP_SVE");
        assert_ne!(hwcap2 & (1 << 1), 0, "the SME persona includes SVE2");
        for bit in [23u32, 24, 25, 26, 27, 28, 29, 30, 37, 39, 40, 41, 42] {
            assert_ne!(hwcap2 & (1u64 << bit), 0, "{name}: HWCAP2 bit {bit}");
        }
        assert_eq!(
            hwcap2 & (1u64 << 38),
            0,
            "{name}: HWCAP2_SME2P1 is not advertised"
        );
        assert!(sme_id, "ID_AA64PFR1_EL1.SME");
        assert_eq!(hwcap2 & (1 << 14), 0, "the SME persona keeps BF16 clear");
    }
}

#[test]
fn max_advertises_every_projected_bit() {
    assert_eq!(bits("max"), (true, true, true, true, true, true));
}

/// FEAT_FP8/FPMR, HWCAP_SVE2P2 and HWCAP2_SVE_B16B16 are advertised for the SVE2 personas
/// only; baseline and sve keep all of them clear.  This is the loader half of the
/// getauxval/procfs guest in `crates/rox-cli/tests/sve2p2_fp8.rs`.
#[test]
fn fp8_and_2023_dpisa_bits_follow_sve2() {
    const FP8: u64 =
        (1 << 48) | (1 << 51) | (1 << 52) | (1 << 53) | (1 << 54) | (1 << 55) | (1 << 56);
    for name in ["sve2", "sme", "sme2", "max"] {
        let (hwcap, hwcap2, _) = load(name);
        assert_eq!(hwcap2 & FP8, FP8, "{name}: the exact FEAT_FP8/FPMR mask");
        assert_ne!(hwcap & (1 << 41), 0, "{name}: HWCAP_SVE2P2");
        assert_ne!(hwcap2 & (1 << 45), 0, "{name}: HWCAP2_SVE_B16B16");
        if name == "sve2" {
            assert_eq!(
                hwcap2 & (1 << 41),
                0,
                "HWCAP2 bit 41 is SME_B16B16, not SVE2P2; a non-SME persona keeps it clear"
            );
        }
    }
    for name in ["baseline", "sve"] {
        let (hwcap, hwcap2, _) = load(name);
        assert_eq!(hwcap & (1 << 41), 0, "{name}: HWCAP_SVE2P2");
        assert_eq!(hwcap2 & FP8, 0, "{name}: no FEAT_FP8/FPMR bits");
        assert_eq!(hwcap2 & (1 << 45), 0, "{name}: HWCAP2_SVE_B16B16");
    }
}

/// The SME group is all-or-nothing: every persona that carries the `sme` flag advertises
/// HWCAP2_SME2 plus the optional groups rox executes and projects the matching ID registers,
/// including the EZT0-enabled SMCR reset; every other persona advertises none of it. This is
/// the guest-visible boundary docs/SME.md section 4 documents.
#[test]
fn sme2_is_advertised_exactly_for_the_sme_personas() {
    use rox_state::{
        ID_AA64PFR1_SME, ID_AA64PFR1_SME2_IMPLEMENTED, ID_AA64SMFR0_SME2_IMPLEMENTED,
        ID_AA64SMFR0_SMEVER, ID_AA64SMFR0_SMEVER_SME2, SMCR_EZT0,
    };

    for name in rox_linux_user::loader::PERSONA_NAMES {
        let persona = persona_named(name).unwrap();
        let config = LoadConfig {
            persona,
            ..LoadConfig::default()
        };
        let image = load_elf_config(&tiny_elf(), &[], &[], &config).unwrap();
        let (_, hwcap2) = auxv(&image.mem, image.auxv);
        if persona.sme {
            for bit in [23u32, 24, 25, 26, 27, 28, 29, 30, 37, 39, 40, 41, 42] {
                assert_ne!(
                    hwcap2 & (1u64 << bit),
                    0,
                    "{name}: HWCAP2 bit {bit} follows the SME persona"
                );
            }
            assert_eq!(hwcap2 & (1u64 << 38), 0, "{name}: SME2P1 stays clear");
            assert_eq!(
                image.state.id_aa64smfr0_el1, ID_AA64SMFR0_SME2_IMPLEMENTED,
                "{name}: the SMFR0 image names every implemented SME2 group"
            );
            assert_eq!(
                image.state.id_aa64smfr0_el1 & ID_AA64SMFR0_SMEVER,
                ID_AA64SMFR0_SMEVER_SME2,
                "{name}: SMEver = 1 matches HWCAP2_SME2"
            );
            assert_eq!(
                image.state.id_aa64pfr1_el1 & ID_AA64PFR1_SME,
                ID_AA64PFR1_SME2_IMPLEMENTED,
                "{name}: PFR1.SME = 2 matches HWCAP2_SME2"
            );
            assert_eq!(
                image.state.smcr_el1() & u64::from(SMCR_EZT0),
                u64::from(SMCR_EZT0),
                "{name}: the SME2 reset enables ZT0 in SMCR_EL1"
            );
            assert_eq!(
                image.state.smcr_el3() & u64::from(SMCR_EZT0),
                u64::from(SMCR_EZT0),
                "{name}: the SME2 reset enables ZT0 in SMCR_EL3"
            );
            assert!(image.state.ezt0_enabled(), "{name}: ZT0 is usable");
        } else {
            for bit in [26u32, 27, 37, 38, 39, 40, 41, 42] {
                assert_eq!(
                    hwcap2 & (1u64 << bit),
                    0,
                    "{name}: SME2-only HWCAP2 bit {bit} stays clear"
                );
            }
            assert_eq!(
                image.state.id_aa64smfr0_el1, 0,
                "{name}: no SME ID image without the persona"
            );
            assert_eq!(
                image.state.id_aa64pfr1_el1 & ID_AA64PFR1_SME,
                0,
                "{name}: PFR1.SME stays clear"
            );
            assert!(!image.state.ezt0_enabled(), "{name}: ZT0 stays disabled");
        }
    }
}
