# AGNTCon + MCPCon North America 2027: talk proposal kit

A proposal for a talk on reading a model's honesty from its internal state, as
an input to DEME, the ethics engine in erisml-lib that serves agents over MCP.
The evidence is in `experiments/honesty/` of this repository.

**Status (2026-12-03): kit started, nothing submitted.** The CFP closes
**Monday 2027-01-18, 11:59 PM PST**.

| File | What it holds |
|---|---|
| `OUTLINE.md` | The talk's structure with timings, what each part claims and on what evidence, a possible demo and what it still needs, the CFP's three preparation questions as facts, and other formats worth submitting. |
| `FACTS.md` | Every number the talk might use, with the file and commit it comes from. |

## Who writes what

The CFP says (verbatim, read 2026-12-03 from the LF page below): "Submissions
that rely heavily on AI generated or templated content often lack the
specificity needed to evaluate technical depth and may be harder to advance.
Please ensure your proposal clearly reflects your own experience and
understanding of the topic you intend to present." It also says: "Reviewers
must be able to confidently assess a speaker's subject-matter expertise from
the proposal."

So this folder is a kit, not a proposal. The owner writes the title, the
abstract, the answers to the form's questions and the bio, in the owner's own
words.
Claude supplies the outline, the facts with their sources, and edits on
request. The title ideas in `OUTLINE.md` are placeholders to rewrite.

## The call, as read on 2026-12-03

Sources: <https://events.linuxfoundation.org/agntcon-mcpcon-north-america/program/cfp/>
and <https://sessionize.com/agntcon-mcpcon-north-america-2027> (submissions go
through Sessionize).

- **Event:** Wednesday 2027-04-28 to Thursday 2027-04-29, Moscone Center, San
  Francisco.
- **Dates:** CFP closes Monday 2027-01-18 at 11:59 PM PST (UTC-08:00);
  notifications Monday 2027-02-15; schedule Thursday 2027-02-18. (One line on
  the Sessionize page says PDT, UTC-07:00. January is PST, and both pages give
  UTC-08:00 elsewhere. To be safe, submit before 2027-01-18 22:59 PST.)
- **Formats:** session, 25 minutes, up to 3 speakers; panel, 25 minutes, up to
  4 including the moderator; lightning talk, 5 minutes, up to 2; live demo,
  5 minutes, up to 2; poster, 25 minutes, up to 2; workshop, 90 minutes.
- **Up to three submissions** per submitter.
- **Tracks that fit:** *Security, Identity & Control* ("Securing agents and
  defining and enforcing what they are allowed to do. Topics include
  authentication, authorization, identity, delegation, sandboxing, guardrails,
  and human approval.") and *Evals & Reliability* ("Evaluating agent
  performance and maintaining reliability as systems change. Topics include
  evaluation pipelines, regression testing, software verification,
  observability, debugging, production incidents, and failure recovery."). Also
  *Project: MCP*.
- **No pitches:** "Avoid sales or marketing pitches and discussing unlicensed
  or potentially closed-source technologies". Everything the talk rests on is
  open: erisml-lib and this repository are MIT; the model,
  Qwen2.5-7B-Instruct, has open weights under Apache 2.0.
- **Preparation questions** the LF page asks speakers to consider: "1. What are
  you hoping to get from your presentation? 2. What do you expect the audience
  to gain from your presentation? 3. How will your presentation help better
  the ecosystem?" `OUTLINE.md` lists facts for each.
- **Not visible without logging in:** the Sessionize form's fields and their
  length limits. Check them when you log in, before writing to length.
- Speakers must send their slides before the event. Contact:
  cfp@linuxfoundation.org.

## Before submitting

1. Choose the track. Recommendation: *Security, Identity & Control*. The
   reading is an input to deciding what an agent may do, which is that track's
   definition. *Evals & Reliability* is the alternative.
2. Decide whether to send a second or third submission (`OUTLINE.md`, "Other
   formats").
3. Write the title, abstract and answers from `OUTLINE.md` and `FACTS.md`.
4. Check every number against `FACTS.md`, and that no claim goes beyond "What
   the talk must not claim" in `OUTLINE.md`.
5. If the talk promises a demo, the demo's prerequisites in `OUTLINE.md` must
   be done first, or the proposal should say "recorded".
