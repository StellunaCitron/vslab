# vslab

Dual-mode Rust and Verus implementation of `slab` 0.4.12. The library name is
`slab`. Native builds retain the upstream three-field representation and
contiguous `impl<T> Slab<T>` layout; verified methods use `#[verus_verify]` and
`#[verus_spec]`, and the map and free-list witness live inline in `src/lib.rs`
only during verification.

`Slab::wf` relates `len` to the occupied map domain and requires every vacant
slot to occur exactly once in the chain from `next` to the vector length.
Verus checks construction, length and emptiness, lookup, vacant-key selection,
insertion, removal, clearing, and free-list repair from a correct occupied count.
Insertion requires room in the key space; `remove` requires an occupied key.

`capacity` remains native because this vstd has no `Vec::capacity` contract.
Allocation policy, compaction, iterators, mutable lookup, trait glue and serde
are outside the proof. `verikit.toml` lists the six upstream unsafe sites in
disjoint and unchecked access.

With a Rust/Verus toolchain on `PATH` (or configured via `VERIKIT_VERUS_BIN` and
`VERIKIT_RUSTC_TOOLCHAIN`), run `cargo vk check-all` and
`cargo vk test --all-features` (powered by
[verikit](https://github.com/StellunaCitron/verikit) via `xtask/`, no sibling
checkout or Python required). The second command enables the two optional serde
integration tests.
