# Data preparation

The default input locations are `dataset/FT-AED` and `dataset/Chattanooga`. The data files are distributed separately. Use the directory arguments to read the files from a different location.

## FT-AED

Place `nashville_freeway_anomaly.csv` inside `dataset/FT-AED`. The loader reads the day ID, milemarker, event markers, UNIX timestamp, and speed, occupancy, and volume for lanes 1 through 4 from this table. It preserves the row order within each timestamp after melting the lane columns and sorting by timestamp and milemarker. Each complete time frame contains 196 nodes.

The split definitions specify validation and test days and additional training exclusions. Day 17 is excluded in all groups. Training uses the remaining days. Occupancy, speed, and volume are scaled by 100, 80, and 25, respectively. The training and clean reconstruction filters use 7,200-second post-event intervals and a 1,800-second lead for crashes. Formal evaluation applies its own label intervals and cooldown policy.

The common evaluation grid uses a trailing 10-frame label window, skips the first 18 frames on each day, and drops the final frame of each day. PhyPro uses its directed within-lane graph, while graph baselines use their original spatial or space-time topology.

## Chattanooga

Place the prepared direction folders `00I24E`, `00I24W`, `00I75N`, `00I75S`, `SR153N`, and `SR153S` inside `dataset/Chattanooga`. Each folder should contain `manifest.json`, `windows.npz`, and `sources.csv`. The manifest identifies the expected archive and node count. The archive supplies the original split assignments, normalized traffic features, directed edges, time encodings, early-stopping masks, and normal observations required by the physics predictor.

For accident-level evaluation, supply `event_source_metadata.csv` alongside the direction folders, or pass its path separately. An eligible reported accident must belong to a test source and have all 31 half-minute endpoints from the report time through 15 minutes after the report in the test split. Each direction can be evaluated independently.
