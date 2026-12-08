from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver


class CpuMJWarpSolver(MJWarpSolver):
    # Read native MuJoCo contacts directly on CPU.
    contact_sensors = False

    @classmethod
    def create_contacts(cls, cfg, solver):
        if not cfg.use_mujoco_cpu or not cfg.use_mujoco_contacts:
            raise ValueError("CPU rover requires native MuJoCo CPU contacts.")
        return None
