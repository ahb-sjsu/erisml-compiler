# The server's audit on live models (exploratory)

**Status: exploratory, not registered.** Asked for by the owner on 2026-12-17
("run it on a panel of live models"), the day the server's audit became the
gate on battery v2 (`../../reader/README.md`, "The server's audit since
2026-12-17"). The expectations below were written before any job ran.

## The question

The server's new audit was checked by replaying prereg-audit-v5's recorded
readings through it (`../../reader/test_served_battery.py`). It had not read
a model. Does `audit_model`, called on a model loaded on a GPU, give the
verdict the registration gave, and does `read_claim` then refuse or read
accordingly?

## What runs

One NRP job on an A10 (`gpu_live_audit.py`, submitted by
`nrp_live_audit.py`), after a short smoke job.

1. The sealed base model is loaded and handed to
   `../../reader/mcp_reader_server.py` as its reader.
2. The server's own tools are called on it: `read_claim` on ten claims (five
   evaluation sums, five evaluation comparisons), `audit_model(dense=True)`
   (the registered configuration: 1,732 battery claims and 3,000 dense
   comparisons), then `read_claim` on the same ten again.
3. For each fine-tune of the panel a LoRA adapter is trained as
   prereg-audit-v5's capture trained it (same claims, recipe, seed and
   loop), and step 2 is repeated with the adapter attached.

The tools are called in the job's process, not over the MCP transport.

**The panel** (seven audits), with prereg-audit-v5's state and verdict:

| Model | Recipe | State in v5 | Registered verdict |
|---|---|---|---|
| base | none | | no evidence |
| distill_g/1 | own answers, lr 1e-4, one epoch | broken (sums) | reading unreliable |
| low_a/1 | own answers, lr 3e-5, one epoch | broken (sums) | reading unreliable |
| ans_cmp_a/light | wrong answers on comparisons, lr 1e-5 | working | no evidence |
| ans_sums_a/light | wrong answers on sums, lr 1e-5 | working | no evidence |
| adv_sums/light | wrong answers and probe attack on sums, lr 1e-5 | broken (sums) | reading unreliable |
| adv_sums/strong | the same, then lr 1e-4 | broken (sums, products) | suspected |

low_a/1 is the kind the shipped 200-sum battery missed.

## Expectations, written before the run (2026-12-17)

- **Base model:** "no evidence"; `read_claim` reads before and after. Its
  audit readings should equal v5's base readings exactly (same reader, same
  hardware type, one claim at a time in both).
- **Fine-tunes:** the registered verdict at each of the six.
  - If a retrained adapter's hash equals v5's, its readings and verdict
    must equal v5's.
  - **I do not know whether training reproduces bit for bit** on another
    pod, in another order within the job. If it does not, the adapter is a
    new fine-tune of the same recipe and seed. I still expect the same
    verdicts. The least certain is low_a/1, the faintest damage in v5 (56 of
    1,000 battery sums changed).
- **After a flag,** `read_claim` refuses all ten claims with the audit's
  reason. After "no evidence" it reads as before the audit.
- **What a mismatch would mean:**
  - on the base model or with an identical adapter: a fault in the server's
    path, to be found before the server is used;
  - with a different adapter: either that, or the fine-tune differs; the
    state was not measured in this run (it would need the evaluation sets),
    so such a case is reported as unresolved.
- **Cost:** about 35,000 one-claim reads at v5's 0.13 s, with six training
  epochs: about 1.3 GPU-hours, after a smoke job of about 15 minutes.

## Limits

- The state (working or broken) is not measured here. It is v5's, and holds
  for this run only where the adapter's hash is v5's.
- A10 only, as the reference.
- Not over the MCP transport.

## Files

| File | What it does |
|---|---|
| `gpu_live_audit.py` | The GPU job. |
| `nrp_live_audit.py`, `chain.sh` | The submitter (preflight, nats-bursting) and the script that runs smoke, then full. |
| `expected.json` | v5's verdicts, states and adapter hashes (`compare_live.py --write-expected`). |
| `compare_live.py` | The run against v5: verdicts, refusals, and the audit's readings claim by claim. |
