# Section 2 supplementary evidence

These saved 2023-only checks support final-report Appendix D.3. They were originally generated on 2026-12-12 under ignored `results/claude_audit/` and copied here without numerical changes.

- `a6_ols_training_amount.csv`: fixed evaluation rows, original full-fold MASE scales, single sampling seed 0; the `full` and `sample_50` rows support Table 18.
- `a6_peak_memory.csv`: November Python `tracemalloc` peaks in decimal MB; divide by 1000 for the approximate decimal GB in the report. These are not process RSS.
- `a6_pdf_gaps.py`: original generation script snapshot. Run from the restored repository root with matching prepared `features_v2/` and baseline dependencies. It also runs cross-service and local-busy checks, writes to `results/claude_audit/`, and can overwrite its summary CSVs. Use a separate reproduction checkout to preserve prior results. This snapshot is evidence for the saved experiment, not a new common five-model benchmark.

Original Section 2 prediction timings come from `../recorded_timing.csv`; they are distinct from the supplementary run timings. No 2024 results or alpha choices were changed.
