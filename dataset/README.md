# Data inputs

`findingMIS-main/data/` holds the 13 files from the supplied findingMIS data directory.
The files contain the original bytes of the Adult, Communities and Crime, housing,
wine, saltmarsh sparrow, Martinez, ruggedness, trust, tsetse and microcredit
inputs, including the original Adult and Communities data dictionaries.

From the project root, prepare the inputs offline:

```bash
python data_provider/data_factory.py
```

The command checks each input under `dataset/findingMIS-main/data/`. To copy
and verify the same inputs in a separate cache, pass `--dataset_root /path/to/cache`.
If that cache already contains a `raw_inputs.zip` from an earlier package,
the command can verify and extract it. A checksum failure identifies the
affected input.

`provenance.json` records the original input archive and its data subdirectory,
the checksum of the earlier data-only archive, and the size and SHA-256 of each
input. Member paths in the manifest are relative to the prepared data directory.
The data files retain their original attributions and terms. The repository's
software license applies to the OSIF code.
