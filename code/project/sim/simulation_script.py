from quad_cloop_model import QuadController
from quad_dynamics_deterministic import DeterministicQuadDynamics
from quad_dynamics_learned import LearnedQuadDynamics

def main() -> None:
    # initial conditions: x, y, z, u, v, w, phi, theta, psi, p, q, r
    ic = [0, 0, 0.05115, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # trajectory file (None defaults to step in z, x, y, yaw)
    path_to_traj = '/home/kelton/deep_learning/code/project/sim/trajectories/circle.txt'
    # flight data files (to avg over)
    file_paths = None
    # simulate controlled model
    learned = True
    if learned:
        checkpoint = '/home/kelton/deep_learning/code/project/learn/checkpoints/mlp/exp_3layer_128nodes_500epochs.pth'
        dyn = LearnedQuadDynamics(checkpoint)
    else:
        dyn = DeterministicQuadDynamics
    QuadController(
        dyn, ic, traj_path=path_to_traj, flight_data_paths=file_paths,
        save_render_imgs=False, render=False, render_trajectories=False,
    )

if __name__ == '__main__':
    main()
