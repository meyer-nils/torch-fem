---
icon: lucide/images
---

# Examples

All examples are Jupyter notebooks from the [examples directory](https://github.com/meyer-nils/torch-fem/tree/main/examples) rendered to HTML. Each notebook contains badges to run it interactively on Binder or Google Colab.

<div id="tag-filter">
<div><span class="label">Physics</span> <button class="tag physics">mechanics</button> <button class="tag physics">thermal</button></div>
<div><span class="label">Analysis</span> <button class="tag analysis">newton</button> <button class="tag analysis">arc-length</button> <button class="tag analysis">modal</button> <button class="tag analysis">harmonic</button> <button class="tag analysis">transient</button></div>
<div><span class="label">Material</span> <button class="tag material">elastic</button> <button class="tag material">orthotropic</button> <button class="tag material">hyperelastic</button> <button class="tag material">plastic</button> <button class="tag material">damage</button></div>
<div><span class="label">Validation</span> <button class="tag validated">Abaqus</button> <button class="tag validated">COMSOL</button> <button class="tag validated">analytical</button> <button class="tag validated">literature</button></div>
</div>

## Basic examples

### Truss

<div class="grid cards" markdown>

-   **Truss elasticity in 2D**

    [![Truss elasticity in 2D](images/examples/basic/truss/elasticity_2D.png)](examples/basic/truss/elasticity_2D.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Truss elasticity in 3D**

    [![Truss elasticity in 3D](images/examples/basic/truss/elasticity_3D.png)](examples/basic/truss/elasticity_3D.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Truss plasticity in 2D**

    [![Truss plasticity in 2D](images/examples/basic/truss/plasticity_2D.png)](examples/basic/truss/plasticity_2D.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">plastic</span> <span class="tag validated">analytical</span>

-   **Truss damage in 2D**

    [![Truss damage in 2D](images/examples/basic/truss/damage_2D.png)](examples/basic/truss/damage_2D.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">damage</span> <span class="tag validated">analytical</span>

-   **Truss modal analysis**

    [![Truss modal analysis](images/examples/basic/truss/modal.png)](examples/basic/truss/modal.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">modal</span> <span class="tag material">elastic</span>

-   **Static heat conduction**

    [![Static heat conduction](images/examples/basic/truss/thermal_static.png)](examples/basic/truss/thermal_static.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span>

</div>

### Planar

<div class="grid cards" markdown>

-   **Minimal example**

    [![Minimal example](images/examples/basic/planar/minimal.png)](examples/basic/planar/minimal.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Cantilever beams**

    [![Cantilever beams](images/examples/basic/planar/cantilever.png)](examples/basic/planar/cantilever.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Plasticity in a plate with hole**

    [![Plasticity in a plate with hole](images/examples/basic/planar/plasticity.png)](examples/basic/planar/plasticity.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">plastic</span> <span class="tag validated">Abaqus</span>

-   **Damage in a plate with hole**

    [![Damage in a plate with hole](images/examples/basic/planar/damage.png)](examples/basic/planar/damage.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">damage</span> <span class="tag validated">COMSOL</span>

-   **Finite strain**

    [![Finite strain](images/examples/basic/planar/finite_strain.png)](examples/basic/planar/finite_strain.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">Abaqus</span>

-   **Snap-through of a cylindrical roof**

    [![Snap-through of a cylindrical roof](images/examples/basic/planar/snap_through.png)](examples/basic/planar/snap_through.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">arc-length</span> <span class="tag material">hyperelastic</span> <span class="tag validated">Abaqus</span>

-   **Snap-back of the Lee frame**

    [![Snap-back of the Lee frame](images/examples/basic/planar/lee_frame.png)](examples/basic/planar/lee_frame.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">arc-length</span> <span class="tag material">hyperelastic</span> <span class="tag validated">Abaqus</span> <span class="tag validated">literature</span>

-   **Third medium contact**

    [![Third medium contact](images/examples/basic/planar/third_medium_contact.png)](examples/basic/planar/third_medium_contact.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">literature</span>

-   **Modal analysis**

    [![Modal analysis](images/examples/basic/planar/modal.png)](examples/basic/planar/modal.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">modal</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Harmonic response**

    [![Harmonic response](images/examples/basic/planar/harmonic.png)](examples/basic/planar/harmonic.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">harmonic</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Static heat conduction**

    [![Static heat conduction](images/examples/basic/planar/thermal_static.png)](examples/basic/planar/thermal_static.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span> <span class="tag validated">Abaqus</span>

-   **Transient heat conduction**

    [![Transient heat conduction](images/examples/basic/planar/thermal_transient.png)](examples/basic/planar/thermal_transient.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">transient</span> <span class="tag validated">Abaqus</span>

</div>

### Axisymmetric

<div class="grid cards" markdown>

-   **Fiber push-out**

    [![Fiber push-out](images/examples/basic/axisymmetric/fiber_push_out.png)](examples/basic/axisymmetric/fiber_push_out.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">damage</span>

-   **Filament-wound pressure vessel**

    [![Filament-wound pressure vessel](images/examples/basic/axisymmetric/wound_pressure_vessel.png)](examples/basic/axisymmetric/wound_pressure_vessel.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

</div>

### Shell

<div class="grid cards" markdown>

-   **Shell cantilever**

    [![Shell cantilever](images/examples/basic/shell/cantilever.png)](examples/basic/shell/cantilever.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Laminate cantilever**

    [![Laminate cantilever](images/examples/basic/shell/cantilever_laminate.png)](examples/basic/shell/cantilever_laminate.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span> <span class="tag validated">Abaqus</span>

-   **Fiber metal laminate cantilever**

    [![Fiber metal laminate cantilever](images/examples/basic/shell/cantilever_fml.png)](examples/basic/shell/cantilever_fml.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span> <span class="tag material">plastic</span> <span class="tag validated">Abaqus</span>

-   **Composite overwrapped pressure vessel**

    [![Composite overwrapped pressure vessel](images/examples/basic/shell/copv.png)](examples/basic/shell/copv.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span> <span class="tag validated">Abaqus</span>

-   **Static heat conduction**

    [![Static heat conduction](images/examples/basic/shell/thermal_static.png)](examples/basic/shell/thermal_static.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span> <span class="tag validated">Abaqus</span>

-   **Plate bending**

    [![Plate bending](images/examples/basic/shell/plate.png)](examples/basic/shell/plate.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Shell plasticity**

    [![Shell plasticity](images/examples/basic/shell/plasticity.png)](examples/basic/shell/plasticity.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">plastic</span> <span class="tag validated">Abaqus</span>

-   **Shell modal analysis**

    [![Shell modal analysis](images/examples/basic/shell/modal.png)](examples/basic/shell/modal.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">modal</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Shell test problems**

    [![Shell test problems](images/examples/basic/shell/test_problems.png)](examples/basic/shell/test_problems.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span> <span class="tag validated">literature</span>

</div>

### Solid

<div class="grid cards" markdown>

-   **Solid cubes with different element types**

    [![Solid cubes with different element types](images/examples/basic/solid/cubes.png)](examples/basic/solid/cubes.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Gyroid**

    [![Gyroid](images/examples/basic/solid/gyroid.png)](examples/basic/solid/gyroid.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Finite strain cantilever**

    [![Finite strain cantilever](images/examples/basic/solid/finite_strain.png)](examples/basic/solid/finite_strain.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">Abaqus</span>

-   **Plasticity**

    [![Plasticity](images/examples/basic/solid/plasticity.png)](examples/basic/solid/plasticity.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">plastic</span> <span class="tag validated">analytical</span>

-   **Inelasticity**

    [![Inelasticity](images/examples/basic/solid/inelasticity.png)](examples/basic/solid/inelasticity.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Isotropic damage**

    [![Isotropic damage](images/examples/basic/solid/isotropic_damage.png)](examples/basic/solid/isotropic_damage.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">damage</span> <span class="tag validated">analytical</span>

-   **Plate damage**

    [![Plate damage](images/examples/basic/solid/plate_damage.png)](examples/basic/solid/plate_damage.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">damage</span> <span class="tag validated">COMSOL</span>

-   **Large stretch and compression**

    [![Large stretch and compression](images/examples/basic/solid/large_stretch.png)](examples/basic/solid/large_stretch.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">analytical</span>

-   **Rubber stretch**

    [![Rubber stretch](images/examples/basic/solid/rubber_stretch.png)](examples/basic/solid/rubber_stretch.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">Abaqus</span>

-   **Warpage of an injection molded part**

    [![Warpage of an injection molded part](images/examples/basic/solid/warpage.png)](examples/basic/solid/warpage.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

-   **Modal analysis**

    [![Modal analysis](images/examples/basic/solid/modal.png)](examples/basic/solid/modal.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">modal</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Transient heat conduction**

    [![Transient heat conduction](images/examples/basic/solid/thermal_transient.png)](examples/basic/solid/thermal_transient.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">transient</span> <span class="tag validated">Abaqus</span>

</div>

### Assembly

<div class="grid cards" markdown>

-   **Coupling a lattice, a solid and a shell**

    [![Coupling a lattice, a solid and a shell](images/examples/basic/assembly/couplings.png)](examples/basic/assembly/couplings.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Bending a plate with a reference point**

    [![Bending a plate with a reference point](images/examples/basic/assembly/planar_rp.png)](examples/basic/assembly/planar_rp.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">Abaqus</span>

-   **Two solids in thermal contact**

    [![Two solids in thermal contact](images/examples/basic/assembly/conductance.png)](examples/basic/assembly/conductance.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span> <span class="tag validated">analytical</span>

</div>

## Optimization examples

### Truss

<div class="grid cards" markdown>

-   **Shape optimization of a truss bridge**

    [![Shape optimization of a truss bridge](images/examples/optimization/truss/shape.png)](examples/optimization/truss/shape.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Size optimization of a lattice**

    [![Size optimization of a lattice](images/examples/optimization/truss/size.png)](examples/optimization/truss/size.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

</div>

### Planar

<div class="grid cards" markdown>

-   **Shape optimization of a fillet**

    [![Shape optimization of a fillet](images/examples/optimization/planar/shape.png)](examples/optimization/planar/shape.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Topology optimization of an MBB beam**

    [![Topology optimization of an MBB beam](images/examples/optimization/planar/topology.png)](examples/optimization/planar/topology.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Fiber orientation optimization of a plate**

    [![Fiber orientation optimization of a plate](images/examples/optimization/planar/orientation.png)](examples/optimization/planar/orientation.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

-   **Combined topology and orientation**

    [![Combined topology and orientation](images/examples/optimization/planar/topology+orientation.png)](examples/optimization/planar/topology+orientation.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

-   **Thermal topology optimization**

    [![Thermal topology optimization ](images/examples/optimization/planar/topology_thermal_static.png)](examples/optimization/planar/topology_thermal_static.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span>

-   **Thermal and mechanical multi-material topology optimization**

    [![Thermal and mechanical multi-material topology optimization](images/examples/optimization/planar/topology_thermal_mechanical.png)](examples/optimization/planar/topology_thermal_mechanical.html)

    <span class="tag physics">thermal</span> <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Neural property fields**

    [![Neural property fields](images/examples/optimization/planar/property_fields.png)](examples/optimization/planar/property_fields.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Fiber patch placement**

    [![Fiber patch placement](images/examples/optimization/planar/fiber_patch_placement.png)](examples/optimization/planar/fiber_patch_placement.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

-   **Orientation optimization for transient heat**

    [![Orientation optimization for transient heat](images/examples/optimization/planar/orientation_thermal_transient.png)](examples/optimization/planar/orientation_thermal_transient.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">transient</span> <span class="tag material">orthotropic</span>

-   **Void identification in a hyperelastic plate**

    [![Void identification in a hyperelastic plate](images/examples/optimization/planar/void_identification.png)](examples/optimization/planar/void_identification.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">hyperelastic</span> <span class="tag validated">literature</span>

-   **Learning a heating controller**

    [![Learning a heating controller](images/examples/optimization/planar/heating_control.png)](examples/optimization/planar/heating_control.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">transient</span>

</div>

### Axisymmetric

<div class="grid cards" markdown>

-   **Learning a hardening law**

    [![Learning a hardening law](images/examples/optimization/axisymmetric/neural_hardening.png)](examples/optimization/axisymmetric/neural_hardening.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">plastic</span>

</div>

### Shell

<div class="grid cards" markdown>

-   **Pressure vessel**

    [![Pressure vessel](images/examples/optimization/shell/pressure_vessel.png)](examples/optimization/shell/pressure_vessel.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span> <span class="tag validated">analytical</span>

-   **Orientation optimization**

    [![Orientation optimization](images/examples/optimization/shell/orientation.png)](examples/optimization/shell/orientation.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

</div>

### Solid

<div class="grid cards" markdown>

-   **Topology optimization of a bracket**

    [![Topology optimization of a bracket](images/examples/optimization/solid/bracket.png)](examples/optimization/solid/bracket.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Topology optimization**

    [![Topology optimization](images/examples/optimization/solid/topology.png)](examples/optimization/solid/topology.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">elastic</span>

-   **Combined topology and orientation**

    [![Combined topology and orientation](images/examples/optimization/solid/topology+orientation.png)](examples/optimization/solid/topology+orientation.html)

    <span class="tag physics">mechanics</span> <span class="tag analysis">newton</span> <span class="tag material">orthotropic</span>

-   **Thermal topology optimization**

    [![Thermal topology optimization](images/examples/optimization/solid/topology_thermal.png)](examples/optimization/solid/topology_thermal.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span>

-   **Heat source recovery**

    [![Heat source recovery](images/examples/optimization/solid/heat_source_recovery.png)](examples/optimization/solid/source_recovery_thermal.html)

    <span class="tag physics">thermal</span> <span class="tag analysis">newton</span>

</div>
