"""Run independent all-atom OpenMM simulations of ACE–ALA–NME in water."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
from geometry import dihedral
from prepare import SOURCE


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--ns', type=float, default=5.0, help='Production length in ns')
    p.add_argument('--equil-ps', type=float, default=500.0)
    p.add_argument('--stride-ps', type=float, default=1.0)
    p.add_argument('--platform', choices=['CPU', 'CUDA', 'OpenCL', 'Reference'], default='CPU')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--pdb', type=Path, default=Path(__file__).parent / 'data/alanine-dipeptide.pdb')
    args = p.parse_args()
    if args.seed <= 0 or args.ns <= 0 or args.equil_ps <= 0 or args.stride_ps <= 0:
        p.error('Positive seed, duration, equilibration and stride required')
    import openmm as mm
    from openmm import app, unit as u
    import importlib.metadata as md
    out = args.out / f'replica_{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    dt = 0.002  # ps, no hydrogen mass repartitioning
    stride = round(args.stride_ps / dt)
    steps = round(args.ns * 1000 / dt)
    eq = round(args.equil_ps / dt)
    if stride < 1 or steps < stride or steps % stride or not np.isclose(stride * dt, args.stride_ps):
        raise ValueError('Production must be an integer multiple of a valid reporting stride')
    pdb = app.PDBFile(str(args.pdb))
    ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.addSolvent(ff, model='tip3p', padding=1.2*u.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME,
                             nonbondedCutoff=1.0*u.nanometer, constraints=app.HBonds,
                             rigidWater=True, ewaldErrorTolerance=5e-4)
    barostat = mm.MonteCarloBarostat(1.0*u.atmosphere, 300*u.kelvin, 25)
    barostat.setRandomNumberSeed(args.seed + 100000)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, dt*u.picoseconds)
    integrator.setRandomNumberSeed(args.seed)
    integrator.setConstraintTolerance(1e-6)
    platform = mm.Platform.getPlatformByName(args.platform)
    props = {'Threads': str(args.threads)} if args.platform == 'CPU' else ({'Precision': 'mixed'} if args.platform in ('CUDA','OpenCL') else {})
    sim = app.Simulation(mod.topology, system, integrator, platform, props)
    sim.context.setPositions(mod.positions)
    residues = {r.name: r for r in mod.topology.residues() if r.name in ('ACE','ALA','NME')}
    if set(residues) != {'ACE','ALA','NME'}:
        raise ValueError('Expected ACE–ALA–NME capped alanine')
    def idx(res, name):
        return next(a.index for a in residues[res].atoms() if a.name == name)
    phi = [idx('ACE','C'), idx('ALA','N'), idx('ALA','CA'), idx('ALA','C')]
    psi = [idx('ALA','N'), idx('ALA','CA'), idx('ALA','C'), idx('NME','N')]
    with (out / 'system.xml').open('w') as f:
        f.write(mm.XmlSerializer.serialize(system))
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(300*u.kelvin, args.seed + 200000)
    sim.step(eq)
    sim.currentStep = 0
    state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
    with (out / 'topology.pdb').open('w') as f:
        app.PDBFile.writeFile(mod.topology, state.getPositions(), f)
    # Full-system DCD at coarser cadence; dihedrals at every requested stride.
    dcd_stride = stride * 10
    sim.reporters.append(app.DCDReporter(str(out/'trajectory.dcd'), dcd_stride, enforcePeriodicBox=True))
    sim.reporters.append(app.StateDataReporter(str(out/'thermo.csv'), stride, step=True,
                         time=True, temperature=True, potentialEnergy=True, density=True, volume=True))
    sim.reporters.append(app.CheckpointReporter(str(out/'checkpoint.chk'), dcd_stride))
    meta = dict(status='running', seed=args.seed, production_ns=steps*dt/1000,
                equilibration_ps=eq*dt, stride_ps=stride*dt, temperature_K=300,
                pressure_atm=1, timestep_ps=dt, friction_ps_inv=1,
                forcefield='Amber14 all / TIP3P', ensemble='NPT', platform=args.platform,
                threads=args.threads, openmm_version=md.version('openmm'),
                input_source=SOURCE if args.pdb.resolve() == (Path(__file__).parent / "data/alanine-dipeptide.pdb").resolve() else str(args.pdb), input_sha256=sha256(args.pdb),
                atoms=mod.topology.getNumAtoms(), phi_indices=phi, psi_indices=psi,
                dcd_stride_ps=dcd_stride*dt)
    (out/'metadata.json').write_text(json.dumps(meta, indent=2))
    angles = []
    for i in range(steps // stride):
        sim.step(stride)
        state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
        xyz = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        angles.append([dihedral(xyz[phi], box), dihedral(xyz[psi], box)])
        if (i+1) % 500 == 0:
            print(f'Replica {args.seed}: {(i+1)*stride*dt/1000:.3f} ns', flush=True)
    a = np.asarray(angles)
    if not np.isfinite(a).all():
        raise RuntimeError('Non-finite dihedrals')
    np.savez_compressed(out/'angles.npz', angles=a, time_ps=np.arange(1,len(a)+1)*stride*dt)
    sim.saveState(str(out/'final_state.xml'))
    meta.update(status='complete', frames=len(a), elapsed_seconds=time.time()-t0,
                angles_sha256=sha256(out/'angles.npz'))
    (out/'metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

if __name__ == '__main__':
    main()
