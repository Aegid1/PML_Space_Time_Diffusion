"""Deterministic, all-atom renderings of representative alanine conformers."""

import numpy as np


ATOM_STYLES = {
    "C": ("#00BFC3", 0.45),
    "N": ("#8077F2", 0.42),
    "O": ("#FF0000", 0.40),
    "H": ("#FFFFFF", 0.30),
}
BOND_RADIUS = 0.12
ALIGNMENT_ATOMS = np.array([6, 8, 10, 14])
REFERENCE_CORE_COORDINATES_NM = np.array([
    [1.454251766204834, 1.5433582067489624, 1.706937313079834],
    [1.5853947401046753, 1.5005555152893066, 1.762519359588623],
    [1.5606247186660767, 1.4143640995025635, 1.8832240104675293],
    [1.6745768785476685, 1.4237375259399414, 1.665536642074585],
])
CAMERA_ROTATION = np.array([
    [0.9090743342999841, 0.1024380754840094, -0.40384439504365155],
    [-0.38718057166485803, -0.15025935148595515, -0.9096775979523151],
    [-0.15386701934564861, 0.9833252605227594, -0.09693488729829536],
])


def extract_topology_atoms_and_bonds(topology):
    atoms = sorted(
        [atom for chain in topology["chains"] for residue in chain["residues"] for atom in residue["atoms"]],
        key=lambda atom: atom["index"],
    )
    return [atom["element"] for atom in atoms], np.asarray(topology["bonds"], dtype=int)


def align_structures(structures):
    reference = REFERENCE_CORE_COORDINATES_NM
    reference = reference - reference.mean(axis=0)
    aligned = []
    for coordinates in structures:
        center = coordinates[ALIGNMENT_ATOMS].mean(axis=0)
        centered = coordinates - center
        u, _, vt = np.linalg.svd(centered[ALIGNMENT_ATOMS].T @ reference)
        # A proper Kabsch rotation preserves chirality; reflections are excluded.
        correction = np.eye(3)
        correction[2, 2] = np.sign(np.linalg.det(u @ vt))
        rotation = u @ correction @ vt
        rotated = centered @ rotation
        aligned.append(rotated)
    return np.asarray(aligned)


def hex_to_rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0


def render_structure(coordinates, elements, bonds, extent, resolution):
    # Orthographic ray tracing of spheres and cylinders.
    supersampling = 2
    size = resolution * supersampling
    xmin, xmax, ymin, ymax = extent
    pixel_size = (xmax - xmin) / size
    x_values = xmin + (np.arange(size) + 0.5) * pixel_size
    y_values = ymax - (np.arange(size) + 0.5) * pixel_size
    depth = np.full((size, size), -np.inf)
    normals = np.zeros((size, size, 3), dtype=np.float32)
    colors = np.ones((size, size, 3), dtype=np.float32)

    def patch_bounds(lower, upper):
        x0 = max(0, int(np.floor((lower[0] - xmin) / pixel_size)))
        x1 = min(size, int(np.ceil((upper[0] - xmin) / pixel_size)))
        y0 = max(0, int(np.floor((ymax - upper[1]) / pixel_size)))
        y1 = min(size, int(np.ceil((ymax - lower[1]) / pixel_size)))
        return x0, x1, y0, y1

    def update(bounds, z_values, normal_values, color, valid):
        x0, x1, y0, y1 = bounds
        if x0 >= x1 or y0 >= y1:
            return
        current = depth[y0:y1, x0:x1]
        visible = valid & (z_values > current)
        current[visible] = z_values[visible]
        normals[y0:y1, x0:x1][visible] = normal_values[visible]
        colors[y0:y1, x0:x1][visible] = color

    def sphere(center, radius, color):
        bounds = patch_bounds(center[:2] - radius, center[:2] + radius)
        x0, x1, y0, y1 = bounds
        dx, dy = np.meshgrid(x_values[x0:x1] - center[0], y_values[y0:y1] - center[1])
        squared_z = radius * radius - dx * dx - dy * dy
        valid = squared_z >= 0
        dz = np.sqrt(np.maximum(squared_z, 0))
        normal = np.stack([dx, dy, dz], axis=-1) / radius
        update(bounds, center[2] + dz, normal, color, valid)

    def cylinder(start, stop, radius):
        vector = stop - start
        length = np.linalg.norm(vector)
        axis = vector / length
        bounds = patch_bounds(np.minimum(start[:2], stop[:2]) - radius, np.maximum(start[:2], stop[:2]) + radius)
        x0, x1, y0, y1 = bounds
        dx, dy = np.meshgrid(x_values[x0:x1] - start[0], y_values[y0:y1] - start[1])
        projection = dx * axis[0] + dy * axis[1]
        quadratic = 1.0 - axis[2] ** 2
        if quadratic > 1e-12:
            linear = -2.0 * axis[2] * projection
            constant = dx * dx + dy * dy - projection * projection - radius * radius
            discriminant = linear * linear - 4.0 * quadratic * constant
            root = np.sqrt(np.maximum(discriminant, 0))
            for sign in (-1, 1):
                dz = (-linear + sign * root) / (2.0 * quadratic)
                position = projection + dz * axis[2]
                valid = (discriminant >= 0) & (position >= 0) & (position <= length)
                normal = np.stack([dx, dy, dz], axis=-1) - position[..., None] * axis
                update(bounds, start[2] + dz, normal / radius, np.ones(3), valid)
        if abs(axis[2]) > 1e-12:
            for endpoint, orientation in ((0.0, -1.0), (length, 1.0)):
                dz = (endpoint - projection) / axis[2]
                radial = np.stack([dx, dy, dz], axis=-1) - endpoint * axis
                valid = np.sum(radial * radial, axis=-1) <= radius * radius
                normal = np.broadcast_to(orientation * axis, radial.shape)
                update(bounds, start[2] + dz, normal, np.ones(3), valid)

    for first, second in bonds:
        # Display the two C=O bonds as paired sticks.
        if {int(first), int(second)} in ({4, 5}, {14, 15}):
            vector = coordinates[second] - coordinates[first]
            offset = np.cross(vector, np.array([0.0, 0.0, 1.0]))
            if np.linalg.norm(offset) < 1e-12:
                offset = np.cross(vector, np.array([0.0, 1.0, 0.0]))
            offset *= 0.09 / np.linalg.norm(offset)
            for sign in (-1, 1):
                cylinder(coordinates[first] + sign * offset, coordinates[second] + sign * offset, 0.06)
        else:
            cylinder(coordinates[first], coordinates[second], BOND_RADIUS)
    for position, element in zip(coordinates, elements):
        color, radius = ATOM_STYLES[element]
        sphere(position, radius, hex_to_rgb(color))

    visible = np.isfinite(depth)
    normal = normals[visible].astype(float)
    light = np.array([-0.45, 0.70, 1.0])
    light /= np.linalg.norm(light)
    halfway = light + np.array([0.0, 0.0, 1.0])
    halfway /= np.linalg.norm(halfway)
    diffuse = np.maximum(normal @ light, 0)
    specular = 0.32 * np.maximum(normal @ halfway, 0) ** 48
    rows, columns = np.nonzero(visible)
    positions = np.stack([x_values[columns], y_values[rows], depth[visible]], axis=1)
    occlusion = np.zeros(len(positions))
    # A local, geometry-based ambient term makes white hydrogens and bonds
    # readable on white, without outlines or changing any atomic coordinates.
    for center, element in zip(coordinates, elements):
        direction = center - positions
        distance = np.linalg.norm(direction, axis=1)
        facing = np.maximum(np.sum(normal * direction, axis=1) / np.maximum(distance, 1e-12), 0)
        radius = ATOM_STYLES[element][1]
        occlusion += 0.35 * radius * radius * facing / np.maximum(distance * distance, radius * radius)
    shade = (0.45 + 0.55 * diffuse) * (1.0 - np.clip(occlusion, 0, 0.30))
    colors[visible] = np.clip(colors[visible] * shade[:, None] + specular[:, None], 0, 1)
    colors = colors.reshape(resolution, supersampling, resolution, supersampling, 3).mean(axis=(1, 3))
    rgba = np.empty((resolution, resolution, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(colors * 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def render_conformers(structures, topology, resolution=800):
    """Render all-atom conformer frames in nm with the report's shared camera and scale."""
    structures = np.asarray(structures, dtype=float)
    elements, bonds = extract_topology_atoms_and_bonds(topology)
    aligned = align_structures(structures)
    # Convert nm to Å to match display radii.
    camera_coordinates = 10.0 * aligned @ CAMERA_ROTATION
    radii = np.asarray([ATOM_STYLES[element][1] for element in elements])
    lower = np.min(camera_coordinates[..., :2] - radii[None, :, None], axis=(0, 1))
    upper = np.max(camera_coordinates[..., :2] + radii[None, :, None], axis=(0, 1))
    center = 0.5 * (lower + upper)
    half_width = 0.56 * float(np.max(upper - lower))
    extent = [float(center[0] - half_width), float(center[0] + half_width), float(center[1] - half_width), float(center[1] + half_width)]
    images = [render_structure(coordinates, elements, bonds, extent, resolution) for coordinates in camera_coordinates]
    return images
