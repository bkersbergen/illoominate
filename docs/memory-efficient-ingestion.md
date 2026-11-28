# Memory-efficient ingestion

VMIS valuation maps external session and item identifiers to dense internal IDs
while constructing native sessions, then restores session values and dtypes in
results. NumPy-backed and Arrow-backed Pandas inputs remain supported and are
not modified. For large CSV datasets, use `pd.read_csv(..., engine="pyarrow",
dtype_backend="pyarrow")` to share compatible Arrow buffers, including chunks.

Training retains item vectors and maximum timestamps; validation preserves
chronology and mapped-item tie ordering. The owned VMIS constructor reuses item
vectors. Inverted lists retain at most `m` sessions per item, with stable recency
ties. Importance evaluation retains population IDs instead of a second dataset.
Capture training keys before consuming a dataset when computing importance.

Unknown validation and sustainable items and null identifiers are discarded,
matching the previous inner joins. Surviving timestamps must be non-null,
non-negative and fit `usize`. Identifier dictionaries are limited to `u32::MAX`
entries; dense integer lookup is bounded by four times dictionary size. Sparse
and signed/unsigned 64-bit external IDs do not allocate by maximum ID.

Public Rust types and borrowed constructors remain compatible. Lower-level
numeric Polars/file APIs retain their existing numeric-ID contracts and `u32`
scoring/timestamp limits; transparent external-ID mapping applies to Pandas VMIS
valuation. TIFU retains its existing mapping path. Dependencies and RNG behavior
are unchanged.

Run `cargo test --locked --lib --bins` and `cargo test --locked --doc` for native
retrieval, recommendation, and fixed-stream LOO/Shapley equivalence tests. After
building and installing the wheel, run
`python -m unittest discover -s python/tests -v` for ingestion contracts.

Detailed experiments and reproduction harnesses remain on
`feature/memory-efficient-ingestion` at `c7af4d4` and the validated candidate
`integration/memory-efficient-ingestion` at `c8795e4` (implementation `0e24452`,
benchmark evidence `f243e74`). Historical measurements describe their recorded
environments; they are not new performance guarantees.
