# Housing example · Change one thing at a time

**Optional design proposal  /  Synthetic records**

Read page 5 of the review edition first. None of these files extends the eight required declarations or changes the acceptance counts. The three YAML files each contain a single complete document. Keep them separate because they reuse the original study name.

| Compare | Change | What should stay fixed |
|---|---|---|
| [a.yaml](a.yaml) and [b.yaml](b.yaml) | Only `data.dataset.path`. [File B](houses-b.csv) reverses [file A](houses-a.csv) and changes column order. | All 640 logical rows and their units, lookup by ID, membership, inputs, target and model. |
| [a.yaml](a.yaml) and [width.yaml](width.yaml) | Only `algorithm.model.hidden_dims`, from two layers of width 128 to two of width 64. | Data, split, transformations, optimisation settings, selection, reporting units and answer keys. |

## Inspect one observation

In each file, read `house_id` as text, `area` in square metres, `bedrooms` as a count, `location` as a category, `age` in years and `sale_price_cad` in Canadian dollars. H0001 has area 65, one bedroom, location North, age 5 and price CAD 327,900. Its row moves from first to last. The logical price is mapped to `sale_price_cad`.

[The reference membership](membership.csv) holds 512 training, 64 validation and 64 test IDs. It was created by shuffling sorted synthetic keys once with seed 42 and recording the assignment. The file is the reference. JRT's proposed random split is free to use its own specified method. The baseline configuration has no automatic link to this CSV. Compare membership explicitly when assessing layouts.

## Scope of the check

All three files satisfy the outer JSON Schema. Running them would require a registered `housing` reader that declares the `path` option, resolves it relative to the configuration file and exposes the stated catalogue. Unknown options belong to registry validation. The illustration checks data correspondence and configuration differences only. It contains no trained weights, performance estimates or implementation.
