# Perception and localisation spec: Phase 4

Dec 24, 2026 · @minhaj

## Goal and scope

The robot works out where it is from its own sensors, not from the simulator. Navigation from Phase 3 then runs on that estimate.

Phase 4 is done when both of these hold:

- Over a full walk through every room, the estimated pose stays within 5 cm and 2° of the true pose at every moment.
- `nav_eval.py` passes the Phase 3 bar (at least 95% success on reachable pairs, zero wall or furniture contacts, zero falls) using the estimated pose.

**The approach:** simulated sensors copy real, buyable parts. Several odometry sources (camera, legs, IMU) are fused in a filter. Drift is corrected by matching depth against the known house model.

**Out of scope:** full SLAM without the house model, moving obstacles and replanning (Phase 5), and starting from an unknown position (kept as a stretch goal in 4e).

This phase runs on branch `phase-4-perception`, as sub-steps 4a to 4f, each with a review gate.

## Sensor suite

Each simulated sensor copies a real part, so the code and the noise carry over to the real robot in Phase 9. Every number goes in `config/sensors.yaml`. The agent fills any blank from the part’s datasheet and cites the page.

| Sensor | Real part | Key specs to copy | Mount | Purpose |
| --- | --- | --- | --- | --- |
| Stereo depth camera | RealSense D435i | 50 mm baseline; global-shutter IR stereo pair; depth FOV 87° × 58°; up to 1280 × 720 at 30 fps; ideal range 0.3–3 m; about 28 cm minimum depth at full resolution; active IR projector | Head, facing forward, pitched 20° down (same pose as the texture work) | Depth for map matching; images for visual odometry |
| Camera IMU | Bosch BMI055, inside the D435i | Noise density, bias stability and sample rates from the BMI055 datasheet and the RealSense SDK’s supported rates | Inside the camera | Visual-inertial odometry; check against the torso IMU |
| Torso IMU | TDK ICM-42688-P | Gyro noise 2.8 mdps/√Hz; accel noise 70 µg/√Hz; bias instability from the datasheet | On the `imu_2` torso body | Main IMU for the filter |
| Short-range ToF | ST VL53L5CX | 8 × 8 zones; 45° × 45° square FOV; up to 4 m; 15 Hz in 8 × 8 mode (check datasheet) | 3 sensors at pelvis height: forward pitched 15° down, and 45° left and right | The floor and low obstacles right in front, where the camera is blind below its 28 cm minimum |
| Foot contact | Force-sensing resistor or microswitch (part open) | Force threshold, hysteresis, debounce delay, all configurable | Heel and toe of each sole (4 total) | Which foot is planted, for leg odometry |
| Joint encoders | Already in the Berkeley Humanoid Lite actuators | Resolution and noise from the BHL docs or code | Every joint | Leg odometry |

**Mass:** add each part’s real mass to its body in the robot MJCF. Then re-run the Phase 1 60-second walk test and `nav_eval.py` to confirm the extra weight doesn’t upset walking.

## Architecture

*Diagram: All sources meet in one filter before navigation sees a pose (Phase 4 data flow · sensors, odometry, map matching, filter, navigation)*

+ D435i camera · IR stereo pair + IMU
+ Torso IMU · ICM-42688-P
+ Feet + encoders · contacts, joints
+ ToF sensors · 3 x VL53L5CX
+ Stereo depth · SGBM on image pair
+ Visual odometry · tracked corners + PnP
+ Leg odometry · planted-foot FK
+ Reference map · from scene + manifest
+ Map matching · point-to-plane ICP
+ Fusion EKF (highlighted) · one pose + covariance
+ EstimatedPose · PoseSource for nav
+ Navigation · Phase 3, unchanged
+ D435i camera → Stereo depth
+ Stereo depth → Visual odometry
+ Stereo depth → Map matching
+ Reference map → Map matching
+ Map matching → Fusion EKF
+ Visual odometry → Fusion EKF
+ Torso IMU → Fusion EKF: predict
+ Feet + encoders → Leg odometry
+ Leg odometry → Fusion EKF
+ Fusion EKF → EstimatedPose
+ EstimatedPose → Navigation
+ ToF sensors → Navigation: safety stop only

Every position estimate goes through the filter, so navigation sees one pose with one uncertainty. The ToF sensors skip the filter: in this phase they can only stop the robot, never steer it.

## 4a: Fix the narrow-spot failures first

Phase 3 passed at exactly 95%, and its failures happen in narrow places. Up to 5 cm of position error will make those worse, so fix them now, while the true pose is still available for debugging.

1. Re-run `nav_eval.py` with 300 pairs and a fixed seed. Group every failure by place and cause: planner found no path, path too close to an edge, follower cut a corner, watchdog stopped it, or it fell.
2. For each narrow place, compare the clear width with the robot’s width plus 2 × the inflation margin. Report any place that is too tight on paper.
3. Fix by cause, in this order: a centring cost in narrow corridors, speed scaling by clearance (slower where it’s tight), and a shorter look-ahead in tight turns. Don’t shrink the safety margin below 0.05 m.
4. Add a “localisation error” test mode: add random pose noise (5 cm, 2°) to the true pose before navigation sees it. This shows how much margin the real estimate will need.

**Gate:** at least 98% success with the true pose, and at least 95% with the 5 cm, 2° noise mode. Show me the failure map before and after.

## 4b: Simulate the sensors, and log everything

Every sensor lives in a house-agnostic `sensors/` package. Each one has its rate, latency and noise from `config/sensors.yaml`, and timestamps on the sim clock. All streams plus the true pose are logged, so the estimators in 4c–4e can be developed on recordings before they run live.

1. **Stereo images:**
   - Add two MuJoCo cameras 50 mm apart for the IR pair. Derive their intrinsics from the D435i field of view.
   - Render grayscale on the GPU with MuJoCo’s offscreen renderer. Default to 848 × 480 (check RealSense’s recommended depth resolution for the D435i).
   - Add read noise and a slight blur. Render a colour image from a third camera at a lower rate (optional).
   - On Windows, if offscreen rendering misbehaves, use WSL2.
2. **Stereo depth:** compute depth with OpenCV `StereoSGBM` on the image pair (already rectified in sim). Measure the error against MuJoCo’s true depth image, binned by distance. It should grow roughly with distance squared, like the real camera’s.
3. **IR projector emulation,** switchable between `passive` and `active`:
   - Cast a fixed fan of rays from the projector’s position with `mj_ray`.
   - Project each hit point into both cameras and draw a dot whose brightness fades with distance.
   - Both images then see the same dots, just as with the real projector. The dot count and brightness are tuning values.
   - Report depth fill rate per room in both modes.
4. **IMUs (camera and torso):**
   - Read MuJoCo accelerometer and gyro sensors at each part’s rate.
   - Add white noise from the datasheet noise density, a constant bias per run, and a bias random walk.
   - Check with an Allan deviation plot that the simulated noise matches the datasheet.
5. **ToF:** for each of the 64 zones, cast a small grid of rays, take the median hit, add noise, and mark zones with no return within 4 m as invalid.
6. **Foot contact:** MuJoCo touch sensors at heel and toe, turned into on/off with a force threshold, hysteresis and debounce delay.
7. **Encoders:** quantise joint positions to the encoder resolution. Compute velocity by finite difference, the way the real robot would.
8. **Timing:** a configurable latency per sensor, plus a small configurable clock offset between camera and IMU, so time-sync bugs show up in sim.
9. **Logging:** record every stream plus the true pose to MCAP files in `logs/` (gitignored), viewable in Foxglove. Add a replay tool that feeds a log into the estimators at any speed.
10. **Viewer:** add toggles for the camera image, depth overlay, ToF zones and foot-contact indicators.
11. **Speed:** measure render and matching time per frame, and the real-time factor. Add a lockstep mode where the sim waits for perception during tests.

**Gate:** show me sample images and depth from 6 rooms; the depth error versus distance plot; the passive-versus-active fill rate per room; Allan deviation plots for both IMUs; and the real-time factor.

## 4c: Three odometry sources

Each source estimates motion on its own and is tested alone against the true pose, on the same recorded walks. That way, when fusion misbehaves, you know which source is at fault.

1. **Recorded test walks:** record 5 standard walks as MCAP logs:
   - a slow loop through every room
   - a fast loop
   - spinning on the spot
   - repeated passes through every doorway
   - a walk facing the plainest walls

   Each walk is about 2 to 4 minutes.
2. **Visual odometry (`perception/vo.py`):** write it yourself, for learning, then compare it against an existing library later.
   - Detect corners in the left image and track them frame to frame.
   - Get each tracked point’s depth from the stereo pair.
   - Estimate camera motion with PnP and RANSAC.
   - Use the IMU’s rotation to predict feature positions during fast turns.
   - Output relative pose with a covariance, plus a quality flag when too few features survive.
3. **Leg odometry (`perception/legs.py`):**
   - Use forward kinematics from the joint encoders.
   - While a foot is planted (from the foot contact sensors), assume it isn’t moving, and work out the body’s velocity from that.
   - Output body velocity with a covariance. Raise the covariance during foot switches and slips.
4. **IMU strapdown:** integrate the torso IMU on its own for orientation and as the filter’s prediction step. Report how fast it drifts with no corrections.
5. **Report per source and per walk:** drift per metre walked, heading drift per minute, and where each one fails (blank walls, fast turns, foot slips).

**Gate:** a drift table per source per walk, plus one top-down plot per walk showing the true path against each source.

## 4d: Fuse them in one filter

An error-state extended Kalman filter (`perception/ekf.py`) combines the sources. Its state is position, velocity, orientation, gyro bias and accelerometer bias.

1. **Predict** with the torso IMU at its full rate.
2. **Update** with each source, using its own covariance:
   - leg odometry velocity, whenever at least one foot is planted
   - visual odometry relative motion, skipped when its quality flag is bad
   - zero-velocity updates when both feet are planted and the joints are still
   - the map-based pose from 4e
3. **Late measurements:** keep a 1 s history of filter states. Apply a delayed measurement at its own timestamp, then re-run the prediction forward to now.
4. **Outliers:** run a chi-square gate on every update, and log each rejection with its source and reason.
5. **Consistency:** on the recorded walks, check the normalised estimation error squared (NEES) against its 95% bounds. A filter that is too confident is worse than one that is a little cautious.
6. **Tune on logs:** do all tuning with the replay tool, never by trial and error in live runs.
7. **Output:** an `EstimatedPose` class implementing the Phase 3 `PoseSource` interface, with covariance.

**Gate:** drift for IMU + legs, then IMU + legs + VO, beside the single sources from 4c; the NEES plot; rejection counts per source.

## 4e: Correct drift against the known house map

Odometry always drifts. Matching what the camera sees against the house model pulls the estimate back.

1. **Reference map:**
   - A script samples points every 1–2 cm, with normals, from the house’s static surfaces: walls, floor, ceiling and fixed furniture.
   - It leaves out every movable part in the manifest (doors, cupboard doors, drawers), because their real state is unknown.
   - Output: `map/reference_cloud.ply`, built from the scene file and manifest only.
2. **Live cloud:**
   - Take stereo depth from 0.3 to 3 m, downsample to 2–3 cm voxels and remove outliers.
   - Transform it with the current estimate.
3. **Align:**
   - Run point-to-plane ICP (Open3D) seeded by the filter, at 1–2 Hz, with a correspondence distance shrinking from 20 cm to 5 cm.
   - Use a robust kernel, so open doors and furniture missing from the map don’t pull the result.
   - Check that Open3D installs on Python 3.11 for this setup; otherwise use WSL2.
4. **Accept or reject a match:**
   - Accept only above a fitness threshold, below an RMSE threshold, and when the correction is plausible (under 0.3 m and 10°).
   - In corridors and at doorways, ICP can’t pin down position along the corridor. Detect this from the alignment’s weak directions, and inflate the covariance along those axes before sending the pose to the filter.
5. **Startup:** begin from the known spawn pose. Test with the start perturbed by up to 0.3 m and 15°.
6. **Lost detection:** in a test, teleport the robot mid-walk. The system must detect sustained ICP failure or large innovations, then stop and report `lost`.
7. **Stretch goal:** global relocalisation from an unknown start, using FPFH features with RANSAC after a spin on the spot. Report rooms that look alike.

**Gate:** the error over all 5 recorded walks with map correction on; corridor and doorway cases with their covariance inflation; the lost-detection test.

## 4f: Navigate on the estimate, then evaluate

Navigation switches from the true pose to `EstimatedPose`. The true pose is used only for scoring and logging.

1. **Swap:** one config line selects the `PoseSource`. Nothing in `nav/` changes.
2. **Uncertainty rules:** above 10 cm position uncertainty (1 sigma), slow to half speed. Above 20 cm, stop and report `uncertain`.
3. **Safety stop only:** if the forward ToF sees anything closer than 0.15 m in the walking direction, stop. Avoiding obstacles is Phase 5.
4. **Viewer:** a ghost robot at the estimated pose next to the real one, a covariance ellipse, and a toggle for both.
5. **Evaluation (`tools/loc_eval.py`):**
   - a full walk through every room, with maximum error, RMSE and heading error
   - `nav_eval.py` with 100 pairs on the estimate, side by side with the true-pose run
   - each repeated with 3 noise seeds
6. **Robustness runs:** projector off (passive), a 5 ms camera–IMU clock offset, and the plainest-wall walk. These may miss the target, but must not crash or fall. Report how far they miss.

**Final gate:** the evaluation report, plus a 1-minute recording of a tap-to-go trip using only the estimate.

## Acceptance checklist

The agent ticks each item with evidence (a plot, log or recording) in `docs/report.md`.

- [ ] 4a: at least 98% `nav_eval` success with the true pose, and at least 95% with 5 cm, 2° injected noise
- [ ] Sensor masses added; the 60 s walk test and `nav_eval` still pass
- [ ] Every sensor value in `config/sensors.yaml` cites its datasheet page, or is marked as a tuning value
- [ ] Simulated depth error grows with distance like the D435i’s; fill rate reported in passive and active modes
- [ ] Allan deviation of both simulated IMUs matches their datasheets
- [ ] All streams and the true pose logged to MCAP and replayable in Foxglove
- [ ] Drift reported for VO, leg odometry and IMU alone, on the 5 recorded walks
- [ ] The filter’s NEES stays within its 95% bounds on the recorded walks
- [ ] With map correction, the error stays within 5 cm and 2° for the whole of every recorded walk
- [ ] Corridors and doorways inflate the covariance instead of giving bad corrections
- [ ] A teleported robot is detected as `lost` and stops
- [ ] `nav_eval` on the estimate: at least 95% success, zero contacts with walls or furniture, zero falls
- [ ] Robustness runs (passive projector, 5 ms clock offset, plain walls) reported, with no crash or fall
- [ ] No room names or coordinates from this flat appear in `sensors/`, `perception/` or `nav/`

## Agent working rules

1. Work on branch `phase-4-perception`. Stop at the gate at the end of each sub-step (4a to 4f) and wait for approval.
2. Build estimators on recorded MCAP logs first; run live only after they work on logs.
3. Never let an estimator read the true pose. The true pose is for scoring only, and a test must fail if anything in `perception/` imports it.
4. Take every sensor value from a datasheet and cite it, or mark it as a tuning value. Never make one up silently.
5. Don’t retrain the walking policy or change the robot beyond adding sensor masses. If walking breaks, report it.
6. Keep code house-agnostic. The reference map is generated from the scene file and the manifest.
7. Record decisions and their dates in `docs/decisions.md`.

**Out of scope:** full SLAM without the house map, avoiding moved or new obstacles, opening doors, the web replay of perception runs, and real hardware.

## Sources

- [RealSense D435i product page](https://realsenseai.com/products/depth-camera-d435i/): depth FOV, resolution, frame rate
- [FRAMOS D435i specifications](https://www.framos.com/en/products/depth-camera-d435i-bulk-22610): 50 mm baseline, active IR stereo, global shutter, 0.3–3 m ideal range
- [D435i guide (OpenELAB)](https://openelab.io/blogs/learn-1/intel-realsense-d435i-depth-camera-guide-complete-overview): minimum depth about 28 cm at full resolution
- [RealSense D435i store page](https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435i.html): BMI055 IMU inside
- [ST VL53L5CX overview](https://st.com/content/st_com/en/campaigns/vl53l5cx-time-of-flight-sensor-multizone.html) and [datasheet](https://cdn.sparkfun.com/assets/6/e/3/0/6/vl53l5cx-datasheet.pdf): 8 × 8 zones, 45° × 45° FOV, up to 4 m, frame rates
- [TDK ICM-42688-P](https://invensense.tdk.com/products/icm-42688-p/): gyro and accelerometer noise density
