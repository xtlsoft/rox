//! Hypervisor-neutral layer: the `Hypervisor -> Vm -> Vcpu` traits with KVM, WHP and HVF
//! (Intel) backends. The guest of the host hypervisor is always x86 (`rox-vmrt`), so backends
//! only need to run a long-mode x86 VM. See docs/design/08.
