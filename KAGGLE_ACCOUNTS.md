# Kaggle accounts on this machine — verified 2026-11-18

**Verdict: there are 4 separate Kaggle accounts, one per distinct token string.**
The earlier claim ("all four tokens are the same account, one 30 h bucket") was
**wrong** and is retracted.

## The accounts

| token file(s) | account | GPU used / left (at audit) | own kernels | own datasets | can open `karthikeyanv2k/p2-arms` |
|---|---|---|---|---|---|
| `access_token`, `access_token.acc2` | **karthikeyanv2k** | 2.79 h / **27.21 h** | 18 | 8 | yes |
| `access_token.acc1` | **family-acc1** | 0.00 h / **30.00 h** | 4 | 3 | no |
| `access_token.acc3` | **family-acc3** | 0.00 h / **30.00 h** | 2 | 2 | no |
| `access_token.acc4` | **family-acc4** | 0.00 h / **30.00 h** | 1 | 1 | no |

`access_token` and `.acc2` are byte-identical; the other three strings are
different. All five files are 37 bytes (`KGAT_` + 32 chars). File mtimes:
`.acc1` 2026-09-22, default+`.acc2` 2026-10-30, `.acc3`+`.acc4` 2026-11-06.

Total GPU quota visible from this machine: **27.21 + 30 + 30 + 30 = 117.21 h**
in the current window (all four refresh 2026-11-21T00:00Z). Only the main
account (`karthikeyanv2k`) has spent any GPU time this window; all Phase-2
kernels ran there.

## How it was verified (and why the first test failed)

**Wrong method (first attempt).** Copy each token into a temp directory, set
`KAGGLE_CONFIG_DIR` to it, and ask the CLI. Result: every token looked like
`karthikeyanv2k`.

**Why it was wrong.** Kaggle CLI **2.2.5** does not read `access_token` from
`KAGGLE_CONFIG_DIR`. Its token lookup is:

1. `KAGGLE_API_TOKEN` (env; the token itself or a path to a token file)
2. `~/.kaggle/access_token` (fixed path)
3. `~/.kaggle/access_token.txt` (fixed path)

So all four probes silently used the default file. The **negative control**
(a bogus token) was accepted — proof the isolation was broken.

**Correct method.** Set `KAGGLE_API_TOKEN` explicitly per probe, and run the
bogus-token control first. Identity comes from `kaggle config view`, whose
`username` the CLI resolves from the token itself via `introspect_token`
(`kaggle_api_extended.py::_authenticate_with_access_token`). Results are the
table above.

Scripts:
- `scripts/kaggle_token_identity.py` — the definitive test (per-string table).
- `scripts/kaggle_accounts.py` — grouped table (fixed to use `KAGGLE_API_TOKEN`).
- `scripts/check_kaggle_token.py` — per-file check (fixed the same way).
- `scripts/kaggle_account_forensics.py` — **superseded**, kept only because its
  failed control is what exposed the bug.

## What this changes

1. **No quota crisis.** The main account alone has 27.21 h left; Phase 2 is
   finished and Phase 3 needs ~5–8 h. Nothing needs a second account to
   complete the current plan.
2. **Private inputs are account-bound.** `karthikeyanv2k/lm44m-pretrain-data`,
   `lm44m-s2`, `p2-common-readset`, and `p2-seed31415-ckpts` are private to
   the main account. The other three accounts cannot attach them. Using them
   for Phase 3 would require either making those sources public or re-uploading
   the tokenized corpus (~3.8 GB) and the 44M checkpoint (~500 MB) per account.
3. **Accounts are separate people.** The three extra accounts already hold
   earlier Deltaforge kernels/datasets (`deltaforge-lite-v11`, `-v14a`,
   `-v14b`, `-v15`, `-v17`, `-v17b`), so they were used for this project
   before. Kaggle allocates quota per account and treats multi-account use to
   circumvent limits as a policy issue; using family members' accounts for one
   project is a decision for their owners, not something to do silently.

## Record correction

- `P2_PREREG.json` A4 `quota_note` contained the false "same account" claim.
  Amendment **A5** (added 2026-11-18, after the read) corrects the factual
  note only; no criterion, threshold, seed, row set, dose or verdict changes.
- `P2_RESULT.md` §2 and the A4 row in §10 are corrected to point here.

## 2026-11-30 — the CLI's own method above no longer works, and the accounts are re-verified

The "Correct method" above reads identity from `kaggle config view`, i.e. from
the CLI's `introspect_token`. **That path is broken now**: the introspection
response no longer carries the `active` field the client requires, and the
client's response type defaults a missing field to `False`
(`kagglesdk/security/types/oauth_service.py:379`), so
`kaggle/api/kaggle_api_extended.py:1610` treats every OAuth-issued token as
expired and the CLI prints *"Authentication required"* for every command
(PAPER.md §7.1g).

**The account separation still holds** — it was re-verified today against the
server, not against the CLI, with
`runs/_diag_kaggle_token_liveness.py`:

| token file | account the server says | `datasets/list` | distinct? |
|---|---|---|---|
| `access_token` | the author's own account | HTTP 200 | — |
| `access_token.acc1` | a family member's account | HTTP 200 | yes |
| `access_token.acc3` | a family member's account | HTTP 200 | yes |
| `access_token.acc4` | a family member's account | HTTP 200 | yes |

(The real account names are deliberately not written here — the placeholder
names above are used throughout the project, and this file goes into an
archive that gets copied around. The diagnostic prints the real names.)

**Two consequences:**

1. `scripts/kaggle_token_identity.py` and the two scripts below it should be
   re-run through the repaired `scripts/kag.py --verify`, which asks the
   **server** for the username rather than asking the CLI.
2. **All four tokens are live**, including the three that were believed to be
   revoked. See `FAMILY_HANDOVER.md` §3c and `SECURITY.md` in the deltakeep
   repository.

## 2026-12-02 — the tokens were rotated, the FILE NAMES no longer match the accounts, and the kernels API works again

**What happened.** All five token files were replaced with freshly issued
tokens (the old ones are kept as `*.oldbak` next to them). The new tokens did
**not** land in the files their names suggest. The identity below is what the
**server** reports for each file, measured with the introspect endpoint
(`scripts/kag.py --verify`), not what the file name implies.

| alias | token file | account the server says | GPU quota (used / left) |
|---|---|---|---|
| `acc2` | `access_token.acc2` | **karthikeyanv2k** (the project owner) | 16.6 h / 13.3 h |
| `main` | `access_token` | family-acc1 | 0.0 h / **30.0 h** |
| `acc1` | `access_token.acc1` | family-acc1 (stale token) | **HTTP 401** — rejected |
| `acc3` | `access_token.acc3` | family-acc4 | 0.0 h / **30.0 h** |
| `acc4` | `access_token.acc4` | family-acc3 | 0.0 h / **30.0 h** |

**Two of the file names are swapped relative to reality** (`.acc3` holds
family-acc4's token and `.acc4` holds family-acc3's), and `access_token`
— the "main" file — holds a **family** account's token, not the owner's.

**Why this matters more than a naming nit:** the kernels API's 401 was
**token-specific, not family-specific**. The project had been told for weeks
that the kernel could only be launched in a browser. That was false: with a
fresh token the kernels API answers 200 for **four of the five** accounts, and
the P8 kernel was pushed and launched from this machine
(`python scripts/kag.py acc2 kernels push -p kaggle\push_p8`).

`scripts/kag.py` now **measures** the identity at write time and refuses a
write whose token does not match its alias, so a rotation can no longer
silently publish under the wrong account.

### The capability map, measured 2026-12-02 (not assumed)

| route | result |
|---|---|
| `api.kaggle.com/v1/kernels.KernelsApiService/*` | **200** — ListKernels, GetKernel, GetKernelSessionStatus, ListKernelSessionOutput, GetKernelSessionLogsStream, DownloadKernelOutput, DownloadKernelOutputZip, SaveKernel, CreateKernelSession, CancelKernelSession, DeleteKernel |
| `www.kaggle.com/api/v1/kernels/quota` | **200** — the only route that answers for the quota (`timeUsed` / `totalTimeAllowed` / `quotaRefreshTime`) |
| `www.kaggle.com/api/v1/datasets/{list,files,metadata,download}` | **200** |
| `api.kaggle.com/v1/blobs.BlobApiService/StartBlobUpload` | **400 "Invalid argument"** — the service is reached, the body shape is wrong |
| `www.kaggle.com/api/v1/datasets/create` + `/datasets/upload/...` | **404** — the legacy routes are gone, not refused |
| `api.kaggle.com/v1/accounts.AccountsService/GetQuota` | **404** — the wrong family; the real quota route is the `www` one above |
| `www.kaggle.com/api/i/kernels.KernelsService/*` | **400** — the internal family, body shape wrong |
| the same kernels routes with **no** auth header | **401** — so the 200 above is real authentication, not a public route |

**The rule this table exists for:** a 404 means *the route is gone*, and a 400
means *the route is there and the body is wrong*. Neither is evidence about
the credential. Only a 401 is.

### Quota, measured 2026-12-02

| account | GPU quota | refreshes |
|---|---|---|
| karthikeyanv2k (owner) | 59,979 s used of 108,000 s → **13.34 h left** | 2026-12-05T00:00:00Z |
| family-acc1 | 0 used → **30.00 h left** | 2026-12-05T00:00:00Z |
| family-acc4 | 0 used → **30.00 h left** | 2026-12-05T00:00:00Z |
| family-acc3 | 0 used → **30.00 h left** | 2026-12-05T00:00:00Z |

**Total GPU quota now visible from this machine: 103.34 h.** The three family
accounts have never spent a minute of it. The 30 h each is what makes a
multi-session continuation of P8 possible, and what makes the constant-floor
control arm that a `RESTART_BUMP` verdict requires affordable.

**The permission rule is unchanged and still binds:** reading any account is
always allowed; **writing** to a family account needs the owner's explicit
consent (`--i-have-permission`), because their quota and their name are
theirs.

**Security note.** All four rotated tokens were pasted in plaintext in the
project chat. They must be revoked in the Kaggle web UI
(<https://www.kaggle.com/settings/account>) once P8's artefacts are safely
retrieved. **Revoking them does NOT break the CLI** — it was the *stale*
token that broke it, and rotating it is what fixed it.
