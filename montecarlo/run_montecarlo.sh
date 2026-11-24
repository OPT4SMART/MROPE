#!/bin/bash
# =============================================================================
# Monte Carlo campaigns of the MRoPE paper (Section IV-B).
#
# Run on the HOST, with the Docker container created by docker/createContainer
# (the repository is mounted in the container as /home/opt4smart/crazychoir_ws).
# Each trial is launched inside the container and stopped after a timeout; the
# container is then stopped to kill every leftover ROS 2 / Webots process.
#
# Usage:
#   ./montecarlo/run_montecarlo.sh <campaign> [first_trial] [last_trial]
#
# Campaigns:
#   n_robots     distributed MRoPE, N in {8, 6, 4}, seed = trial index     (Monte Carlo vs. N figure, MRoPE)
#   centralized  centralized PSF baseline, same N and seeds                (Monte Carlo vs. N figure, centralized)
#   target_vel   N = 5, target path travelled in {35,...,200} s,
#                seed = 200 + trial index                                  (success-rate figure)
#   consensus    distributed ellipse consensus only, N = 5, seed = trial   (Table I)
#
# Defaults: trials 0..49. Results are written in montecarlo/results/<campaign>/<timestamp>/.
# Environment variables: CONTAINER (default: crazychoir_psf).
# =============================================================================
set -u

CAMPAIGN=${1:-}
FIRST=${2:-0}
LAST=${3:-49}
CONTAINER=${CONTAINER:-crazychoir_psf}
WS=/home/opt4smart/crazychoir_ws               # workspace path inside the container
STAMP=$(date +'%Y%m%d_%H%M%S')
RESULTS=$WS/montecarlo/results/$CAMPAIGN/$STAMP  # inside the container (= ./montecarlo/results on the host)
MAX_ITER=1000000

run_in_container() {
  # $1: timeout [s], $2: command executed in the workspace
  docker start "$CONTAINER" > /dev/null
  docker exec "$CONTAINER" bash -c "cd $WS && source /opt/ros/foxy/setup.bash && source install/setup.bash && timeout -s INT $1 $2"
  docker stop "$CONTAINER" > /dev/null
}

case "$CAMPAIGN" in
  n_robots|centralized|target_vel|consensus) ;;
  *) echo "Usage: $0 {n_robots|centralized|target_vel|consensus} [first_trial] [last_trial]"; exit 1 ;;
esac

trap 'echo "Interrupted, stopping $CONTAINER"; docker stop "$CONTAINER" > /dev/null; exit 1' SIGINT SIGTERM

echo "Building the workspace in $CONTAINER..."
docker start "$CONTAINER" > /dev/null
docker exec "$CONTAINER" bash -c "cd $WS && source /opt/ros/foxy/setup.bash && colcon build --symlink-install" || exit 1
docker stop "$CONTAINER" > /dev/null

for ((i=FIRST; i<=LAST; i++)); do
  case "$CAMPAIGN" in
    n_robots|centralized)
      if [ "$CAMPAIGN" = n_robots ]; then LAUNCH=montecarlo_n_robots.launch.py; else LAUNCH=centralized_montecarlo_n_robots.launch.py; fi
      duration=300
      for n_robots in 8 6 4; do
        echo "[$CAMPAIGN] trial $i/$LAST | N=$n_robots | seed=$i"
        run_in_container $(( (duration + 30) * 12 / 10 )) \
          "ros2 launch crazychoir_aggregative $LAUNCH N:=$n_robots duration:=$duration auto_trigger:=1 seed:=$i max_iter:=$MAX_ITER save_path:=$RESULTS/n_robots_$n_robots/$i"
      done
      ;;
    target_vel)
      seed=$((200 + i))
      for duration in 35 45 55 75 100 125 150 200; do
        echo "[$CAMPAIGN] trial $i/$LAST | duration=$duration s | seed=$seed"
        run_in_container $(( (duration + 50) * 12 / 10 )) \
          "ros2 launch crazychoir_aggregative montecarlo_vel.launch.py duration:=$duration auto_trigger:=1 seed:=$seed max_iter:=$MAX_ITER save_path:=$RESULTS/dur_$duration/$i"
      done
      ;;
    consensus)
      duration=90
      echo "[$CAMPAIGN] trial $i/$LAST | seed=$i"
      run_in_container $(( (duration + 30) * 12 / 10 )) \
        "ros2 launch crazychoir_aggregative distributed_ellipse_montecarlo.launch.py N:=5 seed:=$i duration:=$duration save_path:=$RESULTS/$i"
      ;;
  esac
done

echo "Campaign '$CAMPAIGN' finished. Results in ./montecarlo/results/$CAMPAIGN/$STAMP"
