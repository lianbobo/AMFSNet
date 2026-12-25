"""Model diagnostics shared by training and independent evaluation."""
import time
import torch


@torch.no_grad()
def diagnostics(model, nonlinear, surface=False):
    start = time.perf_counter()
    errors = model.evaluate(nonlinear)
    energy = model.energy(nonlinear)
    if surface:
        model.save_surface()
    torch.cuda.synchronize()
    linear = model.linear_seconds
    correction = model.nonlinear_seconds if nonlinear else 0.0
    return dict(
        molecule=model.molecule,
        seed=model.seed,
        phi_units=model.phi_units,
        **{("nonlinear" if nonlinear else "linear"): errors},
        polar_solvation_energy=energy,
        timing=dict(
            linear_predictor_seconds=linear,
            nonlinear_correction_seconds=correction,
            cumulative_solve_seconds=linear + correction,
            test_seconds=time.perf_counter() - start,
        ),
        final_basis_counts=dict(
            laplace=len(model.src_out),
            yukawa=len(model.src_in),
            gaussian=len(model.centers),
            outer_yukawa=len(model.sphere_sources),
        ),
        optimization=model.optimization if nonlinear else dict(epochs=model.epochs),
    )
