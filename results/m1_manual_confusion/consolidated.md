# Open-corpus twin-manual comparison

Deltas are M1-H minus M1 in percentage points for rates and absolute units for MRR.

## By pair

| Pair | Method | Units | Questions | MRR | Recall@5 (page) | Wrong@5 (chunk) | Wrong@5 (page) | Wrong Above Gold | Wrong@5 + Gold Miss (chunk) | Wrong@5 + Gold Miss (page) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| oven | M1 | page | 30 | 0.5740 | 76.67% | 70.00% | 70.00% | 30.00% | 13.33% | 13.33% |
| oven | M1-H | page | 30 | 0.7173 | 83.33% | 50.00% | 50.00% | 20.00% | 10.00% | 10.00% |
| oven | M1-H − M1 | page | 30 | +0.1433 | +6.67 pp | -20.00 pp | -20.00 pp | -10.00 pp | -3.33 pp | -3.33 pp |
| oven | M1 | para512 | 30 | 0.6224 | 73.33% | 50.00% | 56.67% | 26.67% | 10.00% | 13.33% |
| oven | M1-H | para512 | 30 | 0.7155 | 86.67% | 46.67% | 50.00% | 16.67% | 6.67% | 3.33% |
| oven | M1-H − M1 | para512 | 30 | +0.0930 | +13.33 pp | -3.33 pp | -6.67 pp | -10.00 pp | -3.33 pp | -10.00 pp |
| drill | M1 | page | 30 | 0.6076 | 70.00% | 50.00% | 50.00% | 36.67% | 23.33% | 23.33% |
| drill | M1-H | page | 30 | 0.5837 | 66.67% | 56.67% | 56.67% | 36.67% | 20.00% | 20.00% |
| drill | M1-H − M1 | page | 30 | -0.0239 | -3.33 pp | +6.67 pp | +6.67 pp | +0.00 pp | -3.33 pp | -3.33 pp |
| drill | M1 | para512 | 30 | 0.6624 | 80.00% | 43.33% | 46.67% | 26.67% | 13.33% | 13.33% |
| drill | M1-H | para512 | 30 | 0.6393 | 66.67% | 50.00% | 53.33% | 23.33% | 16.67% | 16.67% |
| drill | M1-H − M1 | para512 | 30 | -0.0231 | -13.33 pp | +6.67 pp | +6.67 pp | -3.33 pp | +3.33 pp | +3.33 pp |
| car | M1 | page | 30 | 0.8021 | 90.00% | 70.00% | 70.00% | 13.33% | 6.67% | 6.67% |
| car | M1-H | page | 30 | 0.7256 | 80.00% | 90.00% | 90.00% | 30.00% | 20.00% | 20.00% |
| car | M1-H − M1 | page | 30 | -0.0765 | -10.00 pp | +20.00 pp | +20.00 pp | +16.67 pp | +13.33 pp | +13.33 pp |
| car | M1 | para512 | 30 | 0.7538 | 90.00% | 63.33% | 70.00% | 20.00% | 6.67% | 6.67% |
| car | M1-H | para512 | 30 | 0.6987 | 80.00% | 76.67% | 76.67% | 26.67% | 20.00% | 20.00% |
| car | M1-H − M1 | para512 | 30 | -0.0551 | -10.00 pp | +13.33 pp | +6.67 pp | +6.67 pp | +13.33 pp | +13.33 pp |

## Pooled across pairs

| Pair | Method | Units | Questions | MRR | Recall@5 (page) | Wrong@5 (chunk) | Wrong@5 (page) | Wrong Above Gold | Wrong@5 + Gold Miss (chunk) | Wrong@5 + Gold Miss (page) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All pairs | M1 | page | 90 | 0.6612 | 78.89% | 63.33% | 63.33% | 26.67% | 14.44% | 14.44% |
| All pairs | M1-H | page | 90 | 0.6755 | 76.67% | 65.56% | 65.56% | 28.89% | 16.67% | 16.67% |
| All pairs | M1-H − M1 | page | 90 | +0.0143 | -2.22 pp | +2.22 pp | +2.22 pp | +2.22 pp | +2.22 pp | +2.22 pp |
| All pairs | M1 | para512 | 90 | 0.6795 | 81.11% | 52.22% | 57.78% | 24.44% | 10.00% | 11.11% |
| All pairs | M1-H | para512 | 90 | 0.6845 | 77.78% | 57.78% | 60.00% | 22.22% | 14.44% | 13.33% |
| All pairs | M1-H − M1 | para512 | 90 | +0.0050 | -3.33 pp | +5.56 pp | +2.22 pp | -2.22 pp | +4.44 pp | +2.22 pp |
