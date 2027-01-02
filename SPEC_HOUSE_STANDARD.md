# House standard spec: Phase 6

Dec 31, 2026 · @minhaj · **approved by the owner 2026-12-31**

## Goal, decisions and scope

Anyone can bring a 3D model of their house or building and, with the help of a coding agent, turn it into a model that Roborat can walk, navigate and later train in. For that the project needs a standard, not just a second house.

Phase 6 delivers four things:

| # | Deliverable | File |
| --- | --- | --- |
| 1 | **The house standard**: what a compatible house contains, in which form | `docs/house/STANDARD.md` + a machine-readable schema |
| 2 | **A checker**: one command that says whether a house meets the standard, and what the robot can do in it | `tools/house/check.py` |
| 3 | **A reference house**, made to the standard, with the awkward places real homes have | `houses/reference/` |
| 4 | **A conversion guide for agents**: from any 3D model to a compatible house | `docs/house/CONVERT.md` |

Phase 6 is done when:

- the reference house and the owner's flat both pass the checker
- the robot navigates both, with no code that names either house
- an agent that has only the guide converts a raw 3D model into a house that passes

**Owner decisions (2026-12-31):**

| Topic | Decision |
| --- | --- |
| Second house | A house made for this project, built from a written set of requirements |
| Different homes | The standard never demands a layout. Narrow places are allowed; some places are simply out of reach for the robot |
| Stairs | Must be described in the standard, although the robot cannot use them yet |
| Doors | Open and close on hinges, with weight and proper collision shapes |
| Conversion | A document that lets people use an agent to convert their own model |

**Out of scope:** climbing stairs, opening doors by the handle and picking things up (Phase 7), training skills (Phase 8), retraining walking, scanning real homes. The standard already reserves the data those phases need.

## The main rule: describe the house, do not judge it

Every requirement belongs to one of three classes. This is what lets the standard fit homes that are all different.

| Class | Meaning | Examples |
| --- | --- | --- |
| **Must** | Without it the file is wrong or the simulation cannot run. The checker fails. | Metres, Z up; every door has a hinge line; no parts stuck inside each other when closed; stairs and drops are marked |
| **Should** | It works without it, but less well. The checker warns. | Textures the camera can use; true door weights instead of default ones |
| **Described** | Any value is fine. It is written down, and the checker reports what it means for the robot. | Corridor width, door width, step height, stairs, which way a door swings |

So a house with a 40 cm gap behind the sofa is a valid house. The checker's **access report** then lists every area as one of:

- **reachable**
- **reachable by pushing a door** (names the door)
- **not reachable**, with the reason: too narrow, step too high, stairs, door swings toward the robot, or nothing leads there

The robot's limits are measured from the robot and never written into the house. A smaller or better robot gets a better access report for the same house.

## What a house package contains

```
houses/<name>/
  house.yaml        the description: frame, storeys, rooms, parts, stairs, objects, materials, licence
  visual.glb        what people and the camera see
  collision.*       simple solid shapes, what the physics touches
  build/            generated: MuJoCo scene, robot scenes, map for localisation, web data
  report/           generated: checker result, access report, pictures
```

Only the first three are made by hand or by an agent. Everything in `build/` and `report/` comes from one build command.

`house.yaml` grows out of today's `model/articulations.yaml`, which already describes the 77 moving parts of the flat. Existing fields keep their names wherever possible.

## Requirements

Values marked † are proposals. They are measured or confirmed in 6a before they become part of the standard.

### Frame, storeys and floor

| Class | Requirement |
| --- | --- |
| Must | Metres, Z up, main floor of the start storey at z = 0. Sizes checked against something known, such as a door height |
| Must | Every storey has a name, a floor height and an outline. One flat is one storey |
| Must | The floor has collision wherever one can stand. Its height is true to 5 mm†: a 16 mm step once vanished in our own flat, and a 26 mm sill became 40 mm |
| Must | Every drop of more than 5 cm† is marked as an edge: stairs down, a missing railing, a split level |
| Must | One start place on free, level floor |
| Described | Every sill, threshold, raised floor and ramp, with its height |

### Stairs

| Class | Requirement |
| --- | --- |
| Must | Each flight is listed: which storeys it joins, its outline, direction, number of steps, rise, going (depth of a step) and width |
| Must | Each step has its own collision shape with its true height. No ramp in place of steps |
| Must | Landings are floor and belong to a storey or to the flight |
| Described | Railings, curved or winding flights, open risers |

The robot treats every flight as a no-go area, both up and down. The data is complete enough that a stair-climbing phase can start from it without converting the house again.

### Walls, furniture and collision shapes

| Class | Requirement |
| --- | --- |
| Must | Collision uses simple solid shapes only: boxes, cylinders, convex pieces. Never the raw visual mesh |
| Must | Collision and what one sees agree within 2 cm† up to 1.2 m height, where the robot moves |
| Must | Walls and furniture are closed towards the robot: no holes it could fall into or see through by mistake |
| Should | Loose furniture is a separate object from the building, so that tests can move it |
| Should | No more shapes than needed. The limit† follows from the simulation speed measured in 6a |
| Described | Walls at any angle. Nothing may assume a rectangular layout |

### Doors, cupboards and drawers

| Class | Requirement |
| --- | --- |
| Must | Each moving part is a separate object with its own name |
| Must | Kind (hinge or slide), hinge line, range, which way it opens, and its state at the start |
| Must | Closed: it fills its opening and touches nothing. Over its whole range it passes through nothing fixed |
| Must | Weight, and resistance of the hinge or rail. A default by material and size is allowed and is marked as a default |
| Must | A mark on doors one can walk through (`passage`), as opposed to cupboards |
| Must | Collision shape true to the leaf's size and thickness, including a door that is glass |
| Should | Where the handle is |
| Described | Latch and the force to open it, self-closer, lock. Reserved for Phase 7 |

### Appearance

| Class | Requirement |
| --- | --- |
| Must | See-through surfaces are marked as glass. The depth camera does not see them, and unmarked glass has already misled the robot |
| Should | Large plain walls have a natural fine texture. The camera measures depth from it |
| Should | Mirrors are marked |

### Loose objects

| Class | Requirement |
| --- | --- |
| Should | Each has a size, a weight and a friction value or preset, and a resting place that is not inside something else |

### Rooms, rights and privacy

| Class | Requirement |
| --- | --- |
| Must | Each room has a name and an outline. Names are data only |
| Must | Source and licence of the model and textures |
| Must | A public or private mark. A private house is never committed |

### What a house may be used for

A house need not be complete to be useful. The checker gives a level:

| Level | Enough for | Needs |
| --- | --- | --- |
| 1 | Walking and navigating | Floor, walls, passage doors, drops and stairs, glass, start place |
| 2 | Coping with change (Phase 5 tests) | Also loose furniture as separate objects |
| 3 | Training household skills (Phases 7 and 8) | Also cupboards and drawers, handles, latches, loose objects, real weights |

## The reference house

It is built by a script from a short description, so that it is small, free of rights and easy to change. It is an ordinary small two-storey home, with these places built in on purpose:

| Place | Why |
| --- | --- |
| Doors of 60 to 90 cm, hinged left and right, swinging both ways | Different doors, including ones the robot may not push |
| A sliding glass door with a sill | Glass and steps together |
| A door that starts closed, one that starts half open | Access changes with the doors |
| A corridor and a gap that are too narrow | Must come out as "not reachable: too narrow" |
| A step low enough to cross and one too high | Both sides of the robot's limit |
| Stairs up, and an open stair hole down | Both must be no-go. **Today the planner walks across the hole** (see 6c) |
| One wall and one door that are not at right angles | The flat has only right angles, so our code may assume them |
| A room nobody can reach | Must be reported, not cause an error |
| Cupboards, drawers and loose objects | For level 3 |
| Rooms, sizes and numbers unlike the flat's | Finds hidden assumptions |

**Its weakness:** we make both the house and the code, so it can fit by accident. Three things work against that: the owner's flat must pass the same standard, a set of deliberately broken houses must be refused, and the guide is tested on a model that was not made by our script (6f).

## Steps and gates

Each step ends with a stop for the owner's approval.

### 6a: Inventory and the standard

1. List everything the code needs from a house, with file and line. First findings (2026-12-31):
   - `nav/`, `perception/` and `sensors/` hold no room names. `sim/server.py` and `sim/estimated.py` have this flat's scene as a fixed path, `sim/nav_bridge.py` its manifest, `config/nav.yaml` its map.
   - 29 scripts in `tools/` name rooms or doors of the flat. Many are one-off conversion steps, others are tests with fixed routes.
   - The conversion scripts were written for one GLB. They need Blender, and cut this flat out of a floor of a building.
   - The navigation map knows one storey.
2. Measure the values marked †.
3. Write `STANDARD.md` and the schema.

**Gate 6a:** the owner approves the standard.

### 6b: The checker

1. `check.py <house>` prints pass, warnings or errors, each with the rule, the object and how to fix it. Also as JSON, for agents.
2. It checks the geometry too, not only the text: moves every part through its range, looks for overlaps, compares collision with what one sees, finds unmarked drops.
3. It writes the access report, with a floor plan in colours.
4. A set of small broken houses, one fault each: wrong units, door without a hinge line, part stuck in a wall, unmarked stair hole, unmarked glass, hole in the floor. Each must be refused for the right reason.

**Gate 6b:** the broken houses are all refused, and the flat's result is explained line by line.

### 6c: Drops and stairs in the robot's map

In a small test on 2026-12-31 the planner laid a route straight across a 1 m wide hole in the floor. Stairs up stopped it, because the steps count as obstacles.

1. Floor that is missing, or lower than the robot can step, becomes a no-go area with a safety margin.
2. The same for marked stairs, up and down.
3. Tests with a hole, a flight up, a flight down and a landing.
4. The flat's routes stay as they are.

**Gate 6c:** no route crosses a drop. The flat's regression passes.

### 6d: One build for any house

1. `build.py <house>` makes the scenes, the localisation map and the web data.
2. Move the flat to `houses/<name>/`. Every program takes `--house`; the flat stays the default, so that all commands used today keep working.
3. The flat's scene, map and results stay the same as before.

**Gate 6d:** the flat runs from its package, with the same results.

### 6e: The reference house and the robot in it

1. Build the house, check it, have the owner look at it in the viewer.
2. The robot walks, finds its position, navigates and copes with changes in it, on the estimated pose.
3. Every failure is noted as one of: fault in the house, hidden assumption in the code, or limit of the robot. Assumptions are fixed in general, never for this house.
4. The access report is compared with where the robot really gets to.

**Gate 6e:** results for both houses side by side.

### 6f: The conversion guide, tested

1. `CONVERT.md`, written for an agent that knows nothing about this project:
   - which input it can take (GLB, OBJ, FBX, Blender, IFC), and what to do with a scan
   - the order of work, with a check after each step
   - how to recognise doors, hinges, glass and stairs, and how to prove each find with a picture
   - what it must **ask the owner** and never guess: the scale if nothing known is visible, which way a door swings if it cannot be seen, private or public
   - default weights and frictions by material
   - known mistakes, from what went wrong with the flat
2. Test 1: the reference house, exported as one plain mesh without names, is converted back with the guide only and compared with the original.
3. Test 2: a free house model from someone else, with a suitable licence. It need not look good or be fully reachable; it must pass level 1.
4. Wherever the agent gets stuck, the guide is corrected, not the agent.

**Gate 6f:** both conversions pass the checker.

## Acceptance checklist

- [x] `STANDARD.md` and schema approved by the owner
- [x] The checker refuses every broken house for the right reason
- [x] The access report agrees with where the robot really gets to, in both houses
- [x] No route crosses a drop or stairs
- [x] The flat passes the checker and gives the same navigation results as before (47 checker errors accepted for now by the owner, decision 248)
- [x] The reference house passes at level 3
- [x] The robot navigates the reference house: at least 90% of reachable goals†, no falls, on the estimated pose
- [x] No house names or coordinates in `sensors/`, `perception/`, `nav/` or `sim/`, checked by a test
- [x] An agent with only the guide converts both test models
- [x] No single test run needs the owner's PC for more than 3 hours

## Agent working rules

1. Work on branch `phase-6-house-standard`. Stop at each gate.
2. No retraining of the walking policy.
3. The robot's own limits are measured from the robot, never put into a house file.
4. The robot's estimator, map and planner never read the true state of the simulation, as in Phase 5.
5. Before any run, write in `docs/decisions.md` which seeds are for development and which are kept for the check.
6. The owner's flat stays working after every step.
7. Commit and push only when the owner asks.

## Questions for the owner

1. **Two storeys in the reference house?** Proposed: yes, but only the ground floor is used by the robot. The upper floor is a landing and one room, so that stairs lead somewhere.
2. **May the guide's test 2 use a free house model from the internet?** Proposed: yes, for that test only. It is the only proof that the guide works on a model we did not make.
3. **Variants of the reference house for training?** Since a script builds it, sizes, doors and furniture could vary by a seed, which would help training later. Proposed: keep it possible, build it in Phase 8.
