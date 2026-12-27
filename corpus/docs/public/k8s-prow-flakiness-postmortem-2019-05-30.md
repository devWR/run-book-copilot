---
title: "Kubernetes Prow flakiness postmortem (2019-05-30)"
source: "https://github.com/kubernetes/test-infra/blob/c15dff889739590affa2197a864caf94f4afda6f/docs/post-mortems/2019-05-30.md"
license: "Apache-2.0"
author: "The Kubernetes Authors"
changes: "sections from 'Appendinx' to the end removed (chat log); site markup removed (comments, shortcodes, admonitions, tables, anchors)"
---

# May 30th, 2019 Prow Flakiness

Created by: [Katharine Berry](https://github.com/Katharine)

All times PDT.

## Summary

Increasing test load over time has lead to increased use of I/O resources by the k8s-prow-build
cluster. In the run-up to the Kubernetes 1.15 code freeze, a spike in usage lead to hitting hard
throttling limits, causing I/O operations to take so long that nodes experienced kernel panics
and test code wildly misbehaved.

## Impact

Many tests were failing in surprising ways, or being aborted partway through execution for no clear
reason. Artifacts were frequently not uploaded, causing Spyglass and Testgrid to be unable to see
that the job had ever finished running. The problem lasted for at least seven hours. Due to PRs
failing to merge as expected, 1.15 code freeze slipped a day.

Due to an unrelated monitoring failure, it is difficult to tell exactly what the problem first
became substantial. At peak, 60 PRs were stuck in the merge queue, and no PRs at all had merged for many hours.

## Root Cause

Prow jobs are run in a 100-node cluster. Each node has eight CPUs, 52 GB of RAM, and 250 GB of disk
space. On GCP, IOPS are limited proportionally to disk size. With our 250 GB disks, that gave us
187.5 IOPS per instance. While the majority of our nodes are not touching the disk at all most of
the time, nodes under certain workloads would spike up to large multiples of that:

![](./images/2019-05-30/read-iops-12h.png)

The affected nodes suffered assorted failure modes, which ranged from pods failing, to kubelet
crashes, to kernel panics. While only a minority of nodes were affected at any given time, the
large number of pods that must successfully complete for a job to merge effectively brought us to
a standstill.

## Detection

Multiple users reported jobs that were reported to GitHub as having failed, but which upon
checking the job status actually appeared to still be running. This behaviour is caused by pods
exiting without successfully uploading `finished.json`, which most of our tooling uses to
determine job state.

Due to an unrelated failure, most prow/tide monitoring for the week leading to this incident is
permanently lost, making it difficult to establish how long the cluster was faulty.

## Resolution

We requested and received quota for additional disk space and migrated the cluster to 500 GB disks
instead of 250 GB disks, with a corresponding increase in available IOPS. The cluster became
healthier once the migration was completed.

## Lessons Learned

### What went well

Not much.

### What went poorly

* Prow metrics were not being recorded in the runup to the incident, making it difficult to
 figure out what was going on.
* Alerting for these failures either does not exist or does not work.
* Once the cause had been determined and a fix devised, nothing was done for another two hours.
* The incident caused 1.15 code freeze to slip

### Where we got lucky

* Someone who realised that IOPS were the problem happened to be around to take a look.

## Action items

* Create and/or fix monitoring so that when tide stops doing things the oncall gets paged
  ([#12829](https://github.com/kubernetes/test-infra/issues/12829))
* Establish a process and guidelines for adding new members to the oncall rotation so they are not
  thrown in the deep end without any preparation or extra support.

## Timeline

* [???] IOPS reached a critical point such that cluster availability began degrading
* [13:26] @cblecker reports on Slack that something is wrong with Prow
* [14:11] @Katharine determines that many things are wrong with the Kubernetes nodes and the test pods
* [14:17] @BenTheElder loops in @Random-Liu
* [14:43] @Random-Liu determines the root cause is severe I/O throttling
* [15:02] The current oncaller is given directions on increasing capacity and requests additional disk quota
* [15:14] Additional disk quota is granted
* [17:10] @Katharine realises that capacity was not increased and brings up 55 nodes with 500 GB disks
* [17:41] @BenTheElder begins gradually migrating nodes to the 500GB node pool
* [23:55] @BenTheElder completes the migration to the new node pool, all nodes now have 500 GB disks
* [07:00] Prow is once again merging at its usual rate
