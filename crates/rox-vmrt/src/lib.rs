//! In-VM runtime for the hardware-assisted (V) executor: a bare-metal x86-64 ring-0
//! environment (IDT, shadow paging with PCIDs, LAPIC timer, in-VM GICv3) that hosts the DBT. Built
//! for `x86_64-unknown-none`. See docs/design/08.

#![no_std]
