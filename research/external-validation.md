# External validation plan (not yet executed)

Hypothesis: people running small GRPO/post-training experiments sometimes discover
late that their training has little useful signal, and would use a lightweight
local diagnostic before committing more compute. This is a product hypothesis,
not a demonstrated market or a claim of external adoption.

Existing TRL logs in this project already expose reward standard deviation and
zero-variance fractions. A useful product must solve a problem practitioners still
have after consulting those metrics; simply displaying them again is not evidence
of a commercial gap. Ask what existing tools miss before proposing replacements.

## Learn from an actual recent run

For initial conversations with practitioners, ask:

1. What was the last training run you stopped or reran, and why?
2. How did you decide whether parameters and useful behavior were changing?
3. Which reward, advantage, gradient and checkpoint measurements were available?
4. What did diagnosing it cost in time or compute? What solved it?
5. Could you try the local JSONL inspector on a non-sensitive group sample and
   report what it gets wrong or fails to explain?

Interviews should focus on observed workflows rather than hypothetical interest.
Trials require participant consent and synthetic or redacted examples; credentials
and private model data are outside the scope. No external trials have been completed.

## Record evidence, including rejection

For each consenting trial, record the participant's workload, existing diagnostic method,
installation time, missing telemetry, false alarms, useful findings and whether
they returned to the tool on another run. Keep private feedback private unless the
participant explicitly agrees to publication. Any adoption or time-saving claims
require recorded evidence from completed trials.

## Decision before creating a standalone repository

Split out the generic inspector when another real workload can use it without
importing this project's environment, and feedback clarifies a stable input/output
contract. Prioritize an adapter requested by a user over speculative integrations.
Repeated voluntary use is stronger evidence than praise for the demo. If users
already solve the problem adequately with existing logs, preserve this as a research
case study and revise the product hypothesis.
