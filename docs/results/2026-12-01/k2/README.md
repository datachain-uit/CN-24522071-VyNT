# Exploratory analysis of the TPC-H workload

The analysis covers 154 Spark job templates comprising 22 queries at each of seven input sizes. Each template receives equal weight under the simulator's uniform sampling assumptions. All work estimates are expressed in executor-seconds.

## Work distribution and parallelism

Total work ranges from 36.47 to 7,560.11 executor-seconds. The mean (888.84) exceeds the median (500.43), indicating a right-skewed distribution. Work along the heaviest dependency path ranges from 36.47 to 2,922.19 executor-seconds, with a median of 384.65. The median within-template ratio of critical-path work to total work is 85.70%. This concentration limits opportunities to distribute work across independent branches. Tasks within each stage can still execute concurrently. Under ideal task parallelism, the estimated critical-path duration ranges from 2.74 to 9.72 seconds (median 4.47 seconds).

## Offered load

For ten executors, a target offered load of 0.85 and a mean demand of 888.84 executor-seconds per arrival imply a mean interarrival interval of 888.84 / (10 × 0.85) = 104.57 seconds. The corresponding arrival rate is approximately 0.000009563 jobs per millisecond. Substituting the configured rate of 0.00000956 into the load equation gives 0.00000956 × 1,000 × 888.84 / 10 = 0.8497. This estimate describes incoming demand. Realized utilization also depends on scheduling and execution overhead.

## Work concentration and scheduling implications

The 80 GB and 100 GB groups contain 44 of 154 templates (28.57%) and account for 61.41% of total work. Mean demand rises from 172.7 executor-seconds at 2 GB to 2,141.2 at 100 GB. When short jobs wait behind large jobs, each waiting job contributes to average job completion time. Prioritizing jobs with short estimated critical paths (SJF-CP), or short remaining critical paths (SRPT-CP), could therefore reduce average completion time by allowing multiple short jobs to finish earlier. This is a hypothesis for the K4 baseline evaluation.

The accompanying tables report template-level estimates, means by input size, and arrival-rate calibration. The distribution figure summarizes stage counts, work by input size, and critical-path work.
