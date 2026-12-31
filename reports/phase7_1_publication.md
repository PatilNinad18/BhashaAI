# Phase 7.1 · Publication readiness

**Status** · Local research release. The semantic gate failed and 535 statistical audit decisions remain deferred.

## Public source snapshot

The extracted tree contained 105 files. The new repository includes those paths, the [MIT license](../LICENSE) for original code and two screenshots from the local production build. The [Workspace](../docs/images/workspace.png) shows empty input with experimental modes disabled. The [Research page](../docs/images/research.png) shows the reported evaluation and limitations.

The review verified the public selection and nine inference source hashes. The bundled Swagger assets, license and notice match the upstream npm archive. The credential scan found no access credentials. The snapshot excludes model weights, datasets, private review files, logs and notebooks.

The public configuration uses project-relative locations with the [documented overrides](../README.md#2-configure-local-files). Worker identities use the backend, Python version and package pins. The three retained regression IDs identify validation cases by sequence number and task. They contain no names, contact details, source text or translations.

The public selection and configuration loader have new SHA-256 digests. The original research selection had SHA-256 `f88a4fec929cdc569032b1d664839dd1fb7b2500a63ea8db4d24d46bd1d68c5f` and the original `config.py` had SHA-256 `5c952ae8e5aa4895066c979285cf99a8a5f6598fda02bfa6573fe6619fa3299e`. The recorded research plan, configuration, manifest and prediction hashes refer to the original runs. The model revisions and adapter provenance are preserved.

Fresh Windows environments passed 34 API tests and 20 frontend tests, TypeScript, ESLint and the production build. The API and both Python 3.10.0 workers passed `pip check`. Both workers matched the frozen versions, imported their model libraries and reported a CUDA 12.6 build. These installation checks ran without loading model weights. See the [installation steps](../README.md#run-locally) and [third-party notices](../THIRD_PARTY_NOTICES.md).

## Audit and disposition

The original repository had one reachable commit (`8b9e5c1`) and 198 tracked files. The audit examined the committed tree, the ignored paths, notebook output counts, report contents, image metadata and the working index. A signature scan found no matching common access tokens, private keys or cloud access keys. No tracked private environment file, model checkpoint, adapter binary or model archive was found. A signature scan cannot establish absence of all secrets.

| Original 57 paths | Classification | Disposition |
| --- | --- | --- |
| 26 authoring and reference files | Private | Removed from the index. Contains authored training material, validation drafts and evaluation sources. |
| 17 notebooks | Private or further review | Removed from the index. Sixteen contain saved outputs, including the dataset exploration and held-out runs. One is empty. |
| 3 GPU logs | Private | Removed from the index. Contains time-stamped local telemetry. |
| 6 root PNG files | Further review | Removed from the index. Three duplicate pairs of generated plots. |
| 4 comparison and review JSON files | Private | Removed from the index. Contains case-linked assessments, hashes and selection evidence. |
| 1 aggregate chart | Publishable | Retained. The development plot shows aggregate scores and stage timings only. |

Three additional paths were removed from the index. These were the supplemental research assessment JSON, a machine-specific dependency inventory and an empty file named after a README anchor. All 59 local copies were verified present. The updated ignore rules match zero tracked files. The historical README was preserved in the ignored local cache.

The history scan found machine-specific paths in 52 files. The source snapshot excludes older research reports with local paths, private case references and links to private notebooks, along with fixture-dependent research tests. The full local repository retains them.

## Original local release verification

| Check | Result |
| --- | --- |
| API and worker CPU tests | 31 passed |
| Qwen and IndicTrans2 CPU suites | 126 passed in each environment |
| Frontend tests | 20 passed |
| TypeScript, ESLint and production build | Passed |
| Package checks | Installed model and API pins matched. Frontend lockfile matched the package manifest. |
| CPU artifact verification | Both snapshots, the step-300 adapter and the pinned inference files passed. |
| Windows launcher | Frontend HTTP 200, API healthy, zero jobs, experimental modes disabled. Graceful shutdown returned exit code 0. Alternate loopback ports 5174 and 8001 were used. |

The original release check used installed environments. The full model suites require the separately retained local notebooks and authoring inputs.

## Before publishing

1. Confirm the publication identity, destination and visibility. The adapter and private authored examples require separate distribution approval.
2. Check the remaining device items in the [local release checklist](phase7_local_release.md). IndicTrans2 cancellation and recovery are developer-reported. Qwen cancellation, idle GPU release, matched cold/warm API timing, zoom, reduced motion and screen-reader behavior are pending.

The original Git history was preserved. No upload or publication occurred.
