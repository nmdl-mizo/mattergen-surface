# R5 Sensitivity of the facet composition to failures

- Input: failures per target `${PROJECT_ROOT}/fcc-surface/runs/20261111_coarse-epa-trainseed-rep/results/regression_s42.json` (V.lost_t :353-370, lost.lost_breakdown), facet counts per target `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n54_facet_15targets.json` (counts_by_target). The facet counts agree with per_target_counts of regression_s42.json for all 45 values (ValueError otherwise)
- (a) Exclude failures: count of each facet / (requested − failures). (b) Put failures into the denominator (requested 128) as `unassigned`: count of each facet / 128, unassigned = failures / 128
- Majority = the category with the largest count. For (a) among the 3 facets, for (b) among the 3 facets + unassigned
- lost_facet_known / lost_facet_unknown: lost.lost_breakdown of regression_s42.json (failures whose facet is known but have no EPA_post / failures whose facet is unknown or not ok)

| target | requested | failed | (known/unknown) | counts 111/100/110 | (a) composition 111/100/110 | (b) composition 111/100/110/unassigned | majority (a) | majority (b) | change | 1st count | 2nd count |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -5.7 | 128 | 1 | 0/1 | 127/0/0 | 1.0000/0.0000/0.0000 | 0.9922/0.0000/0.0000/0.0078 | 111 | 111 | none | 127 | 0 |
| -5.6 | 128 | 0 | 0/0 | 128/0/0 | 1.0000/0.0000/0.0000 | 1.0000/0.0000/0.0000/0.0000 | 111 | 111 | none | 128 | 0 |
| -5.5 | 128 | 1 | 0/1 | 127/0/0 | 1.0000/0.0000/0.0000 | 0.9922/0.0000/0.0000/0.0078 | 111 | 111 | none | 127 | 0 |
| -5.4 | 128 | 0 | 0/0 | 128/0/0 | 1.0000/0.0000/0.0000 | 1.0000/0.0000/0.0000/0.0000 | 111 | 111 | none | 128 | 0 |
| -5.3 | 128 | 0 | 0/0 | 128/0/0 | 1.0000/0.0000/0.0000 | 1.0000/0.0000/0.0000/0.0000 | 111 | 111 | none | 128 | 0 |
| -5.2 | 128 | 0 | 0/0 | 111/17/0 | 0.8672/0.1328/0.0000 | 0.8672/0.1328/0.0000/0.0000 | 111 | 111 | none | 111 | 17 |
| -5.1 | 128 | 0 | 0/0 | 0/128/0 | 0.0000/1.0000/0.0000 | 0.0000/1.0000/0.0000/0.0000 | 100 | 100 | none | 128 | 0 |
| -5.0 | 128 | 1 | 1/0 | 0/121/6 | 0.0000/0.9528/0.0472 | 0.0000/0.9453/0.0469/0.0078 | 100 | 100 | none | 121 | 6 |
| -4.9 | 128 | 2 | 2/0 | 0/14/112 | 0.0000/0.1111/0.8889 | 0.0000/0.1094/0.8750/0.0156 | 110 | 110 | none | 112 | 14 |
| -4.8 | 128 | 0 | 0/0 | 0/0/128 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000/0.0000 | 110 | 110 | none | 128 | 0 |
| -4.7 | 128 | 2 | 2/0 | 0/0/126 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/0.9844/0.0156 | 110 | 110 | none | 126 | 0 |
| -4.6 | 128 | 5 | 5/0 | 0/0/123 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/0.9609/0.0391 | 110 | 110 | none | 123 | 0 |
| -4.5 | 128 | 2 | 2/0 | 0/0/126 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/0.9844/0.0156 | 110 | 110 | none | 126 | 0 |
| -4.4 | 128 | 0 | 0/0 | 0/0/128 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/1.0000/0.0000 | 110 | 110 | none | 128 | 0 |
| -4.3 | 128 | 3 | 3/0 | 0/0/125 | 0.0000/0.0000/1.0000 | 0.0000/0.0000/0.9766/0.0234 | 110 | 110 | none | 125 | 0 |

- **Number of targets whose majority facet differs between (a) and (b): 0 / 15**
- Total failures: 17 / total requested 1920 (lost_total=17 in regression_s42.json, lost_total=17 and requested_total=1920 in n54_facet_15targets.json)
