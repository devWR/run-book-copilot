---
title: "Kubernetes Boskos outage postmortem (2019-03-26)"
source: "https://github.com/kubernetes/test-infra/blob/419721d896d8be203bcac5391d91447aad08d732/docs/post-mortems/2019-03-26.md"
license: "Apache-2.0"
author: "The Kubernetes Authors"
changes: "sections from 'Apendix' to the end removed (chat log)"
---

# March 26th, 2019 Boskos Outage

All times in PDT (UTC-7).

## Summary

The Boskos instance responsible for vending GCP projects to test jobs got stuck in a crash loop
due to a hidden bug that was unexpectedly deployed at night. Consequently, all jobs that needed
a project from boskos (including a required job for all kubernetes/kubernetes PRs) failed for
just over nine hours, while on-call was sleeping.

## Impact

All jobs depending on boskos failed between 2019-02-25 23:04 and 2019-02-26 08:12. As a result
it was impossible to merge any PR in kubernetes/kubernetes during those nine hours, because
`pull-kubernetes-e2e-gce` would always fail. There were similar effects on other projects during
this time period. On `pull-kubernetes-e2e-gce` alone, 70 failures were caused by this outage.

## Root Cause

A [bug was introduced](https://github.com/kubernetes/test-infra/commit/02110870507abdeb93dfd6205c70f82145f8993c#r32917192)
in a commit that landed in December last year, that when deployed would cause Boskos to be unable
to start up. Nobody actually attempted to deploy Boskos until last week (2019-03-20). However, while
the StatefulSet that runs Boskos was successfully updated, the actual pod was not replaced due to
lack of any configuration to do so, and nobody noticed the lack of functional change.

At around 17:20, several hours before the outage, we started upgrading the Prow clusters from Kubernetes
1.11 to 1.13. The build cluster has 150 nodes, and each update takes five minutes, so for this entire
process to complete would take about ten hours. Several hours later, nothing looked amiss, and we
went to bed.

At 23:04 the node running the only Boskos pod was drained to be replaced with a 1.13 node, and boskos
was moved to a new node. At this point it used the StatefulSet's spec, which specified a newer image
version with the bug. As a result, boskos was never able to come up on the new node.

## Detection

Users reported issues at 02:50 (via GitHub), 05:16 and 06:27 (both via Slack). While monitoring
[clearly shows the failure](http://velodrome.k8s.io/dashboard/db/boskos-dashboard?orgId=1&from=1553576353087&to=1553615983139),
no alerting caught it.

## Resolution

Once the bug was found, a new image was built and deployed at 10:04. Boskos recovered immediately,
and the projects left hanging open were cleaned up over the next few minutes. Tests began passing
shortly thereafter.

## Lessons Learned

### What went well

- Once people were around to deal with it, the problem was resolved in fairly short order.

### What went poorly

- Beginning a ten-hour deploy process shortly after 5pm when we only have coverage until 6pm is probably inadvisable
- Deployments should be monitored to verify that some actual deployment actually occurred (or, if that's not feasible, not performed at all)
- Boskos' StatefulSet is not configured to perform updates, leading to surprising lack of action
- It appears that the change committed in December was never tested
- Unlike much of Prow, boskos deployments are handled manually, increasing the room for error

### Where we got lucky

We didn't, really.

## Action Items

- Update Boskos' configuration so deployments actually happen as expected ([#11956](https://github.com/kubernetes/test-infra/issues/11956))
- Automate Boskos deploys ([#11957](https://github.com/kubernetes/test-infra/issues/11957))
- Improve alerting around boskos status ([#11953](https://github.com/kubernetes/test-infra/issues/11953))

## Timeline

- [12-05 16:21] Crashloop bug preventing Boskos from updating is introduced
- [03-20 16:46] Boskos StatefulSet spec is updated but the pod is not updated
- [03-26 17:40] Kubernetes node upgrade is initiated on the build cluster
- [03-26 23:04] The node hosting boskos is drained. The replacement pod is stuck in a crash loop. (**outage starts**)
- [03-26 02:50] The outage is reported on GitHub by @mborsz
- [03-26 05:16] The outage is reported on Slack by @chenk008
- [03-26 06:27] The outage is reported on Slack again by @liggitt
- [03-26 07:16] @Katharine wakes up and notices the Slack reports
- [03-26 07:37] @liggitt finds the cause of the failure
- [03-26 08:10] @Katharine successfully deploys a fixed Boskos (**outage ends**)
