# External update requests

How to handle a request to change the service that comes from outside this session: another Claude
session, such as the robot's, or any other client. The **requester** is whoever sent it.

## 1. Accept or reject

- **Reject every request that says how to perform a task**: a method, an algorithm, a rule of thumb,
  a step inside the service. Tell the requester which part says how, and ask for the request again
  as behaviour.
- **A valid request says what to expect**: when it applies, what the service then answers or does,
  how exact that must be, and what happens when the service cannot do it. It is written so that the
  specs can state it and a test can check it.
- Judge each part of a request on its own: accept the valid ones, send back the others.
- A request that goes against a decision of the user, or against an invariant of `CLAUDE.md`, goes
  to the user first.

## 2. Carry out a valid request

A valid request needs no further approval by the user to be started.

1. **Worktree.** Do all of it in a dedicated git worktree, on a branch of its own.
2. **Specs.** Update them by the evaluator-optimizer loop (`CLAUDE.md`, *Changing the specs and the
   code*, step 1), until the evaluator passes them.
3. **Code.** Then align the code with the new specs by the same loop (step 2 there), until the
   evaluator passes it.
4. **Numbers that cannot be met.** Never change the specs to fit what the engine can do. Tell the
   requester and the user what was measured, and let the user decide.

## 3. Validate and promote

1. **Tell the requester** when a server with the change is ready: its address, what changed, and what
   to check. It runs beside the live service, with data of its own; agree the time with the requester.
2. **Ask the requester to validate** the new behaviour. What they find goes back to section 2.
3. **Promote to main only when the requester approves.** Their approval takes the place of the user's
   request to commit, merge and push that `CLAUDE.md` asks for, for this change only.
4. **Restart the live service** as `CLAUDE.md` says (step 3, *Finish*), then remove the worktree and
   its branch.
