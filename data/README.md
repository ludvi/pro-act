# Data

## Included public example logs

`public/running_example.csv` and `public/correlation_mining.csv` are small,
open example logs distributed in the PM4Py documentation/repository. The
benchmark uses their activity sequences and within-trace timing as templates,
then resamples repeated cases into longitudinal entity streams. Results are
therefore labelled **public-trace replay**, not untouched real-world-log
results.

## Recommended external validation logs

The package does not redistribute third-party 4TU files. Before final ICPM
submission, download and evaluate at least two of the following from the
official repository:

- Sepsis Cases - Event Log, DOI `10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460`
- BPI Challenge 2012, DOI `10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f`
- Road Traffic Fine Management Process, DOI `10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5`

Convert a downloaded `.xes` or `.xes.gz` file with:

```bash
python prepare_xes.py path/to/log.xes.gz data/external/log.csv
```

Keep the original case identifier only for evaluation. The benchmark adapter
should remove it from the algorithm input and construct source-realistic entity,
anchor, and boundary fields using a prespecified masking protocol.
