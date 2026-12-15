# results

`frozen/` holds the records that were frozen before the final results were seen, and the acceptance report:

| File | Content |
|---|---|
| `frozen/acceptance_criteria.md` | the acceptance criteria of the two runs |
| `frozen/human_audit_criteria_20261118.json` | the judging guidance of every checklist question for the reviewers |
| `frozen/human_audit_formal30_20261118.json` | the 30 outfits of the human audit and the SHA-256 of the sample files |
| `frozen/human_audit_freeze_20261118.json` | the freeze of the audit: sampling rule, seed, strata, SHA-256 of the criteria and sample |
| `frozen/acceptance_report_20261123.md`, `frozen/acceptance_report_20261123.json` | the acceptance of both runs (`scripts/tools/acceptance_report.py`) |

The criteria and the records of the human audit were frozen before the formal human audit and the final results were
seen, and the acceptance report applied them (the dates are in the file names). In the files here the people involved
are not named ("the thesis author"), and internal documents and a private run are named by a description (the written
decisions of a date, the formal run in the private archive). The rules, thresholds, sample and numbers are as frozen;
where one of these files records the SHA-256 of another, the value is that of the file here. The files as they were
frozen are kept in the private archive, with these SHA-256 values:

| File | SHA-256 as frozen |
|---|---|
| `frozen/acceptance_criteria.md` | `949aa6b7fc27969d3c655814445899e5c22dfb8346334167966148d1f7f4a13b` |
| `frozen/acceptance_report_20261123.json` | `a987000638274598355c69b95e4c416c65ea45d66b47a03d350e87edc45429b3` |
| `frozen/acceptance_report_20261123.md` | `52d34efbf3ea505398f5efeda1f2f2bbaa1021b1d9bda364093270df149e94ee` |
| `frozen/human_audit_criteria_20261118.json` | `a869f2e50dfa395e4ea7ebac676458daba7caeefb0193b927d84c93d92343dc4` |
| `frozen/human_audit_formal30_20261118.json` | `7d1ce9dd1f9fc7c4ed7a448cf66dd2ccd276ac37685cde56a156d22c4a7e280e` |
| `frozen/human_audit_freeze_20261118.json` | `1c921d9b69be833c37ccf5e76920027d80466b7b9f4e77ea32525870a0455818` |

The results of the runs are in the run folders (Release assets); [docs/results.md](../docs/results.md) shows them.
