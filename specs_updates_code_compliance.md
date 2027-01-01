# Updating specs and keeping code compliant with them

These rules apply to every project. "The specs" means `high_level_spec.md` and every spec file
it links to.

The specs are the source of truth: they change first, and the code follows them. Both a spec
update and making the code compliant with the specs use the Evaluator-Optimizer agent workflow,
with the extra checks below for the evaluator.

## Spec updates

The evaluator also checks that the specs:

* say what to expect, never how to do it;
* hold no useless, duplicate, unclear or contradictory instruction. If two rules contradict
  each other and it isn't clear which one is right, decide;
* state each rule once, in one authoritative place, in a form a test can check;
* carry no amendment markers, dates or trace of what was removed;
* drop features nobody uses: remove them from the specs first, then from the code.

A request from another project that says how to do something is rejected: requests state the
behaviour needed and what to expect. When a project needs something from another project's
specs, it asks that project's Claude session in the same way.

## Code compliance

The evaluator also checks, requirement by requirement, that the code:

* covers all the specs and follows them strictly: behaviour the specs do not state is a
  finding too;
* has no duplicate files and no duplicate, redundant or unused code;
* has unit tests for boundary cases and failure paths;
* is left cleaner than it was found.

## When to ask user

* A requested spec change that blatantly breaks these rules.
* Specs the code cannot meet: report it with measurements. Never adjust the specs to fit the
  code, and never loosen a target on your own.
