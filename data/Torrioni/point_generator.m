%% MPM Material Point Generator - Torrioni
% Generates material points and boundary conditions for the Torrioni slope
%clear; clc;

% MeshToolbox (repo root) and its subfolders, located relative to this script
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', '..', 'MeshToolbox_2022d')));

%% =============================================================================
%%                              CONFIGURATION
%% =============================================================================

script_dir = fileparts(mfilename('fullpath'));
geometry_dir = fullfile(script_dir, 'archive/rialba');

% Boundary polygon from domain.txt
full_domain_coords = readmatrix(fullfile(geometry_dir, 'domain.txt'), 'NumHeaderLines', 1);
if isequal(full_domain_coords(1,:), full_domain_coords(end,:))
    full_domain_coords(end,:) = [];
end

% Material regions from regions.txt: header line "x y material piece", then the polygon
% vertices. Each piece is one polygon, several pieces can share a material.
regions_data = readmatrix(fullfile(geometry_dir, 'regions.txt'), 'NumHeaderLines', 1);

% % Optional truncation of the domain to save DOFs, in the same coordinates as domain.txt
% % (before the origin shift). Inf / -Inf = no cut. The cut lines become the new bottom
% % and right edges, so the shift below puts them on grid lines and the strong BCs follow.
% % Keep the bottom cut well below the soft layer (layer bottom ~ -111 at x = -100,
% % ~ -116 at x = -180) and check the stresses under the towers against an uncut run.
% DOMAIN_CUT = struct('y_bottom', Inf, 'x_right', Inf);
% 
% if isfinite(DOMAIN_CUT.y_bottom) || isfinite(DOMAIN_CUT.x_right)
%     full_area = polyarea(full_domain_coords(:,1), full_domain_coords(:,2));
%     x_lo = min(full_domain_coords(:,1)) - 1;
%     y_hi = max(full_domain_coords(:,2)) + 1;
%     y_lo = max(DOMAIN_CUT.y_bottom, min(full_domain_coords(:,2)) - 1);
%     x_hi = min(DOMAIN_CUT.x_right,  max(full_domain_coords(:,1)) + 1);
%     cut_box = polyshape([x_lo x_hi x_hi x_lo], [y_lo y_lo y_hi y_hi]);
%     clipped = intersect(polyshape(full_domain_coords, 'Simplify', false), cut_box);
%     if clipped.NumRegions ~= 1
%         error('Domain cut leaves %d separate regions; move the cut lines', clipped.NumRegions);
%     end
%     full_domain_coords = clipped.Vertices;
%     fprintf('Domain cut (y_bottom = %g, x_right = %g): area %.0f -> %.0f m^2\n', ...
%         DOMAIN_CUT.y_bottom, DOMAIN_CUT.x_right, full_area, polyarea(full_domain_coords(:,1), full_domain_coords(:,2)));
% end

cell_size = 1/4;
gauss_points = 2;          % Gauss points in 1D formula

% 'whole_cells' : a cell is seeded with all its Gauss points if its centre is inside the
%                 domain (staircase boundary, no partly filled cells)
% 'gauss_points': every Gauss point inside the domain is kept, but a cut cell left with
%                 fewer than MIN_PTS_PER_CUT_CELL points is dropped (one point leaves
%                 zero-energy modes in the cell, i.e. a singular stiffness matrix)
SEEDING = 'gauss_points';
MIN_PTS_PER_CUT_CELL = 2;

% Toe of the conglomerate (lowest vertex shared with the debris): replaced, between the
% points TOE_CUT m along its two edges, by a straight segment ('chamfer') or by a circular
% arc tangent to both edges ('fillet', radius TOE_CUT*tan(wedge/2)); the cut piece goes to
% the debris. 0 = sharp toe.
TOE_CUT = 3.57;             % m
TOE_SHAPE = 'fillet';     % 'chamfer' or 'fillet'

% Shift so the domain's bottom edge is y = 0 (the grid starts at (0,0)) and the
% right edge (vertical cut, fixed) falls on a grid line; the left corner then sits
% slightly right of x = 0. The same shift must be applied to the fracture polylines.
origin = min(full_domain_coords, [], 1);
width  = max(full_domain_coords(:,1)) - origin(1);
origin(1) = max(full_domain_coords(:,1)) - ceil(width / cell_size) * cell_size;
full_domain_coords = full_domain_coords - origin;

FULL_DOMAIN = region(full_domain_coords(:,1).', full_domain_coords(:,2).');

if TOE_CUT > 0
    regions_data = cut_toe(regions_data, 3, 4, TOE_CUT, TOE_SHAPE);   % materials 3 = conglomerate, 4 = debris
end

% One region per piece; pieces smaller than a cell are slivers and are dropped
piece_ids = unique(regions_data(:,4));
MATERIAL_REGIONS = struct('material', {}, 'domain', {});
for k = 1:numel(piece_ids)
    piece_rows = find(regions_data(:,4) == piece_ids(k));
    P_piece = regions_data(piece_rows, 1:2) - origin;
    if polyarea(P_piece(:,1), P_piece(:,2)) < cell_size^2
        continue
    end
    MATERIAL_REGIONS(end+1) = struct('material', regions_data(piece_rows(1), 3), ...
        'domain', region(P_piece(:,1).', P_piece(:,2).'));
end

figure
FULL_DOMAIN.draw
axis equal

hold on
for k = 1:numel(MATERIAL_REGIONS)
    MATERIAL_REGIONS(k).domain.draw
end
axis equal

% Cell centers covering the domain's bounding box, from the origin
% up to the first multiple of cell_size beyond the domain
% (tolerance: the right edge is a multiple of cell_size up to round-off)
nx_cells = ceil(max(full_domain_coords(:,1)) / cell_size - 1e-9);
ny_cells = ceil(max(full_domain_coords(:,2)) / cell_size - 1e-9);
xc = cell_size/2 : cell_size : nx_cells*cell_size - cell_size/2;
yc = cell_size/2 : cell_size : ny_cells*cell_size - cell_size/2;


% Generate material points using Gauss quadrature
[gauss_1d, weights_1d] = get_gauss_quadrature(gauss_points);

% 1) Reference tensor-product rule (defined once)
[Xi, Eta] = ndgrid(gauss_1d(:), gauss_1d(:));          % ng-by-ng
[Wx, Wy]  = ndgrid(weights_1d(:), weights_1d(:));      % ng-by-ng

xi  = Xi(:).';                                          % 1-by-(ng^2)
eta = Eta(:).';
wref = (Wx .* Wy);                                      % ng-by-ng
wref = wref(:);                                         % (ng^2)-by-1
nq = gauss_points^2;

% 2) All cell centers
[Xc, Yc] = ndgrid(xc, yc);                              % cells_x-by-cells_y

Xc = Xc(:); Yc = Yc(:);                                 % nCells-by-1
nCells = numel(Xc);

% 3) Map: x = xc + (hx/2)*xi, y = yc + (hy/2)*eta
X = Xc + (cell_size/2) * xi;                                   % nCells-by-nq
Y = Yc + (cell_size/2) * eta;

mat_points = [X(:), Y(:)];
% 4) Weights: |J| = hx*hy/4 (constant for rectangles)
jacobian = cell_size * cell_size / 4;
% Same layout as X, Y (nCells-by-nq): column q holds weight of Gauss point q,
% so W(:) is ordered like X(:) (cell index fastest)
W = repmat(jacobian * wref.', nCells, 1);
gauss_weights = W(:);

% Keep only points inside the boundary; apply the same mask to points and weights
switch SEEDING
    case 'whole_cells'
        in_cell = inpolygon(Xc, Yc, FULL_DOMAIN.Borders.X, FULL_DOMAIN.Borders.Y);
        inside  = repmat(in_cell, 1, nq);       % same layout as X, Y
        inside  = inside(:);
        material_id = repmat(material_at(Xc, Yc, MATERIAL_REGIONS), 1, nq);
        material_id = material_id(:);
    case 'gauss_points'
        inside = inpolygon(mat_points(:,1), mat_points(:,2), ...
                           FULL_DOMAIN.Borders.X, FULL_DOMAIN.Borders.Y);
        % one row per cell (cell index fastest in X(:)), drop cells with too few points
        inside_cell = reshape(inside, nCells, nq);
        n_in = sum(inside_cell, 2);
        fprintf('Cut cells with 1/2/3 points: %d/%d/%d; dropped (< %d points): %d cells, %d points\n', ...
            sum(n_in == 1), sum(n_in == 2), sum(n_in == 3), MIN_PTS_PER_CUT_CELL, ...
            sum(n_in > 0 & n_in < MIN_PTS_PER_CUT_CELL), sum(n_in(n_in < MIN_PTS_PER_CUT_CELL)));
        inside_cell(n_in < MIN_PTS_PER_CUT_CELL, :) = false;
        inside = inside_cell(:);
        material_id = material_at(mat_points(:,1), mat_points(:,2), MATERIAL_REGIONS);
    otherwise
        error('Unknown SEEDING ''%s'' (use ''whole_cells'' or ''gauss_points'')', SEEDING);
end
mat_points    = mat_points(inside, :);
gauss_weights = gauss_weights(inside);
material_id   = material_id(inside);

fprintf('Seeding: %dx%d cells, %d material points inside the domain\n', ...
    nx_cells, ny_cells, size(mat_points, 1));
if any(material_id == 0)
    error('%d material points fall outside every material region', sum(material_id == 0));
end

figure
plot(mat_points(:,1), mat_points(:,2), '.', 'MarkerSize', 1);
axis equal



% Material properties, row k = material k of regions.txt (E, sigma_c in kN/m^2, rho in t/m^3)
% sigma_c: intact Hoek-Brown tensile strength (UCS Arosio 2019, m_i = 10, 6, 21);
% debris: no data, set high so that it never damages
% PLACEHOLDERS: E of 'debris' (detriti superficiali) is invented, to be replaced
MATERIAL = struct( ...
    'name', {'calcare di Gorno', 'argillite', 'conglomerate', 'debris'}, ...
    'E',    {2.18e7, 0.08e7, 2.94e7, 0.01e7}, ...
    'nu',   {0.25, 0.24, 0.27, 0.22}, ...
    'rho',  {2.8, 2.3, 2.6, 2.2}, ...
    'sigma_c', {7210, 1170, 4670, 1e5}, ...
    'Gc',   {0.48, 0.48, 0.48, 0.48});      % kN/m, not used by level 2


% Phase field, level 2 (pf_driver "tensile_stress_threshold"); zeta is exported per particle (zeta_p)
PHASE_FIELD = struct('length_scale', 1.0, 'degradation', 0, 'zeta', 60);

% Pre-existing fractures induced by an initial history field along polylines:
%       H_0(x) = psi_c*(1 + B*(1 - d(x)/l0)/zeta)  if d(x) <= l0, else 0
%       with d(x) the distance from the fracture polyline and psi_c = sigma_c^2/(2E) of the
%       particle. The reaction term is then 1 + B*(1 - d/l0), so c_min ~ 1/(1+B).
% Each file: header line "x y", then the vertices in order along the fracture,
% in the same coordinates as domain.txt (the origin shift is applied here).
CRACK = struct('B', 1e2);
FRACTURES = struct( ...
    'file',    {'fracture_torrione1-2.txt', 'fracture_torrione2-3.txt', ...
                'fracture_torrione3-4.txt', 'fracture_torrione4-5.txt'}, ...
    'enabled', {true, true, true, true});

% Strongly imposed boundary conditions (on grid nodes)
BOUNDARY_S = struct('fix_bottom_x', true, 'fix_bottom_y', true,...
    'fix_right_x', false, 'fix_right_y', false);

g=-9.81;                                % m/s^2

% The solver computes the body force as rho_p*b_p*V_p, so b_p is an acceleration.
% In the kN-m system used for E and Gc, mass is in t (= kN*s^2/m): rho in t/m^3
% and g in m/s^2 give rho*g directly in kN/m^3 (= -25.506), with no conversion.

%% =============================================================================
%%                           COMPUTATION
%% =============================================================================
DOMAIN.max_x=max(FULL_DOMAIN.Borders.X);
DOMAIN.min_x=min(FULL_DOMAIN.Borders.X);

DOMAIN.max_y=max(FULL_DOMAIN.Borders.Y);
DOMAIN.min_y=min(FULL_DOMAIN.Borders.Y);

% Setup computational grid (with buffer zones). Cells are the seeding cells,
% so the grid spacing is cell_size and particles sit at Gauss points of grid cells.
buffer_cells = 0;
GRID = struct(...
    'min_x', 0, 'min_y', 0, ...
    'hx', cell_size, 'hy', cell_size, ...
    'Nx', nx_cells + buffer_cells, 'Ny', ny_cells + buffer_cells);
GRID.max_x = GRID.min_x + GRID.Nx * GRID.hx;
GRID.max_y = GRID.min_y + GRID.Ny * GRID.hy;

fprintf('Grid: %dx%d cells, cell size: %.3fx%.3f m, extent [0, %.2f] x [0, %.2f] m\n', ...
    GRID.Nx, GRID.Ny, GRID.hx, GRID.hy, GRID.max_x, GRID.max_y);

% Grid nodes
x_g = GRID.min_x + GRID.hx*(0:GRID.Nx);
y_g = GRID.min_y + GRID.hy*(0:GRID.Ny);
[Xg, Yg] = meshgrid(x_g, y_g);

strong_bc_x = int32(zeros((GRID.Nx+1) * (GRID.Ny+1), 1));
strong_bc_y = int32(zeros((GRID.Nx+1) * (GRID.Ny+1), 1));

tol_bc = 1e-4;
bottom_nodes = (abs(Yg(:) - DOMAIN.min_y) < tol_bc & Xg(:)>=DOMAIN.min_x & Xg(:)<=DOMAIN.max_x);
right_nodes  = (abs(Xg(:) - DOMAIN.max_x) < tol_bc & Yg(:)>=DOMAIN.min_y & Yg(:)<=DOMAIN.max_y);

if BOUNDARY_S.fix_bottom_x
    strong_bc_x(bottom_nodes) = int32(1);
end
if BOUNDARY_S.fix_bottom_y
    strong_bc_y(bottom_nodes) = int32(1);
end
if BOUNDARY_S.fix_right_x
    strong_bc_x(right_nodes) = int32(1);
end
if BOUNDARY_S.fix_right_y
    strong_bc_y(right_nodes) = int32(1);
end

fprintf('Strong BCs: %d bottom nodes, %d right nodes\n', sum(bottom_nodes), sum(right_nodes));

figure
plot(FULL_DOMAIN.Borders.X, FULL_DOMAIN.Borders.Y, 'k-'); hold on
plot(Xg(strong_bc_x==1), Yg(strong_bc_x==1), 'rs', 'MarkerSize', 3);
axis equal; title('Nodes with strong BCs');

% Initial history field from the enabled fractures (overlapping bands: max)
l0 = PHASE_FIELD.length_scale;
Gc_p = [MATERIAL(material_id).Gc].';
sigmac_p = [MATERIAL(material_id).sigma_c].';
psi_c_p = sigmac_p.^2 ./ (2 * [MATERIAL(material_id).E].');

H_init = zeros(size(mat_points, 1), 1);
for k = 1:numel(FRACTURES)
    if ~FRACTURES(k).enabled
        continue
    end
    P_crack = readmatrix(fullfile(geometry_dir, FRACTURES(k).file), 'NumHeaderLines', 1);
    P_crack = P_crack - origin;
    FRACTURES(k).points = P_crack;

    % Distance of every material point from the fracture polyline
    d_crack = distance_to_polyline(mat_points(:,1), mat_points(:,2), P_crack);

    % Level-2 phase-field eq.: (1 + zeta*<H/psi_c - 1>)*c - 4*l0^2*lap(c) = 1
    in_band = d_crack <= l0;
    H_init(in_band) = max(H_init(in_band), psi_c_p(in_band) .* ...
        (1 + CRACK.B * (1 - d_crack(in_band) / l0) / PHASE_FIELD.zeta));

    fprintf('Fracture %s: %d vertices, %d particles seeded\n', ...
        FRACTURES(k).file, size(P_crack, 1), sum(in_band));
end
fprintf('Initial history field: max H_0 = %.3e\n', max(H_init));

figure
plot(FULL_DOMAIN.Borders.X, FULL_DOMAIN.Borders.Y, 'k-'); hold on
seeded = H_init > 0;
scatter(mat_points(seeded,1), mat_points(seeded,2), 4, H_init(seeded), 'filled');
for k = find([FRACTURES.enabled])
    plot(FRACTURES(k).points(:,1), FRACTURES(k).points(:,2), 'r-');
end
axis equal; colorbar; title('Initial history field H_0');

% Per-particle material properties from the region each particle belongs to
E_p   = zeros(size(mat_points, 1), 1);
nu_p  = zeros(size(mat_points, 1), 1);
rho_p = zeros(size(mat_points, 1), 1);

figure
plot(FULL_DOMAIN.Borders.X, FULL_DOMAIN.Borders.Y, 'k-', 'HandleVisibility', 'off'); hold on
for m = unique(material_id).'
    in_m = material_id == m;
    E_p(in_m)   = MATERIAL(m).E;
    nu_p(in_m)  = MATERIAL(m).nu;
    rho_p(in_m) = MATERIAL(m).rho;

    fprintf('Material %d (%s): %d particles (%.0f m^2) with E = %.3e kN/m^2, sigma_c = %.4g kN/m^2\n', ...
        m, MATERIAL(m).name, sum(in_m), sum(gauss_weights(in_m)), MATERIAL(m).E, MATERIAL(m).sigma_c);

    plot(mat_points(in_m,1), mat_points(in_m,2), '.', 'MarkerSize', 1, ...
        'DisplayName', MATERIAL(m).name);
end
axis equal; title('Materials'); legend;

NP = size(mat_points, 1);
fprintf('Generated %d material points\n', NP);

weak_bc_x = int64(zeros(NP,1));
weak_bc_y = int64(zeros(NP,1));

weak_bc_x_val=zeros(NP,2);
weak_bc_y_val=zeros(NP,2);



%% =============================================================================
%%                            DATA EXPORT
%% =============================================================================

% Assemble data structure for export
DATA = struct(...
    "num_particles", NP, ...
    "x", mat_points(:,1), ...
    "y", mat_points(:,2), ...
    "dprops", struct(...
        "rho_p", rho_p, ...
        "V_p", gauss_weights, ...
        "M_p", rho_p .* gauss_weights, ...
        "Young_p", E_p, ...
        "Poisson_p", nu_p, ...
        "b_x_p", zeros(NP,1), ...
        "b_y_p", g*ones(NP,1), ...
        "t_x_p", zeros(NP,1), ...
        "t_y_p", zeros(NP,1), ...
        "f_ext_x_p", zeros(NP,1), ...
        "f_ext_y_p", zeros(NP,1), ...
        "ph_field_p", ones(NP,1), ...
        "ell0_p", PHASE_FIELD.length_scale * ones(NP,1), ...
        "k_p", PHASE_FIELD.degradation * ones(NP,1), ...
        "Gc_p", Gc_p, ...
        "sigmac_p", sigmac_p, ...
        "zeta_p", PHASE_FIELD.zeta * ones(NP,1), ...
        "H_p", H_init, ...
        "ux_p", zeros(NP,1), ...
        "uy_p", zeros(NP,1), ...
        "vx_p", zeros(NP,1), ...
        "vy_p", zeros(NP,1), ...
        "mom_x_p", zeros(NP,1), ...
        "mom_y_p", zeros(NP,1), ...
        "Dux_p", zeros(NP,1), ...
        "Duy_p", zeros(NP,1), ...
        "eps_xx_p", zeros(NP,1), ...
        "eps_yy_p", zeros(NP,1), ...
        "gamma_xy_p", zeros(NP,1), ...
        "sigma_xx_p", zeros(NP,1), ...
        "sigma_yy_p", zeros(NP,1), ...
        "sigma_xy_p", zeros(NP,1), ...
        "f_ext_penalty_x_p",zeros(NP,1), ...
        "f_ext_penalty_y_p",zeros(NP,1), ...
         "f_int_penalty_x_p",zeros(NP,1), ...
        "f_int_penalty_y_p",zeros(NP,1), ...
         "f_int_x_p",zeros(NP,1), ...
        "f_int_y_p",zeros(NP,1), ...
         "weak_bc_x_val", weak_bc_x_val(:,1),...
         "weak_bc_x_penalty_param",weak_bc_x_val(:,2),...
        "weak_bc_y_val", weak_bc_y_val(:,1),...
        "weak_bc_y_penalty_param",weak_bc_y_val(:,2)...
    ), ...
    "iprops", struct(...
        "labels", int64(0:NP-1)',...
        "weak_bc_x", weak_bc_x,...
        "weak_bc_y", weak_bc_y...
    ), ...
    "grid_properties", struct(...
        "nx", GRID.Nx, ...
        "ny", GRID.Ny, ...
        "hx", GRID.hx, ...
        "hy", GRID.hy ...
    ), ...
    "node_info", struct(...
        "bc_x", strong_bc_x, ...
        "bc_y", strong_bc_y ...
    ), ...
    "grid_vars", struct(...
        "x_g", Xg(:), ...
        "y_g", Yg(:), ...
        "Dux", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "Duy", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "ux", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "uy", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "vx_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "vy_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "mom_x_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "mom_y_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_ext_x_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_ext_y_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_int_x_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_int_y_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_ph_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "ph_field_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "M_g", zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_ext_penalty_x_g",zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_ext_penalty_y_g",zeros((GRID.Nx+1)*(GRID.Ny+1), 1),...
         "f_int_penalty_x_g",zeros((GRID.Nx+1)*(GRID.Ny+1), 1), ...
        "f_int_penalty_y_g",zeros((GRID.Nx+1)*(GRID.Ny+1), 1)...
    ));

% Export to gzipped JSON (next to this script, not in MATLAB's current folder)
json = jsonencode(DATA);
json_file = fullfile(script_dir, "DATA.json");
fid = fopen(json_file, "w");
fprintf(fid, '%s', json);
fclose(fid);
gzip(json_file);
delete(json_file);

%% =============================================================================
%%                           HELPER FUNCTIONS
%% =============================================================================

function [points, weights] = get_gauss_quadrature(n)
    % Returns Gauss-Legendre quadrature points and weights for [-1, 1] interval
    switch n
        case 1
            points = 0;
            weights = 2;
        case 2
            points = [-1/sqrt(3); 1/sqrt(3)];
            weights = [1; 1];
        case 3
            points = [-sqrt(3/5); 0; sqrt(3/5)];
            weights = [5/9; 8/9; 5/9];
        case 4
            p1 = sqrt((3 - 2*sqrt(6/5))/7);
            p2 = sqrt((3 + 2*sqrt(6/5))/7);
            w1 = (18 + sqrt(30))/36;
            w2 = (18 - sqrt(30))/36;
            points = [-p2; -p1; p1; p2];
            weights = [w2; w1; w1; w2];
        case 5
            p1 = sqrt(5 - 2*sqrt(10/7))/3;
            p2 = sqrt(5 + 2*sqrt(10/7))/3;
            w1 = (322 + 13*sqrt(70))/900;
            w2 = (322 - 13*sqrt(70))/900;
            points = [-p2; -p1; 0; p1; p2];
            weights = [w2; w1; 128/225; w1; w2];
        otherwise
            error('Gauss quadrature only supports 1-5 points');
    end
end

function R = cut_toe(R, mat_c, mat_d, a, shape)
    % Replace the lowest vertex V shared by the mat_c and mat_d polygons with a segment
    % ('chamfer') or a tangent arc ('fillet') between T1, T2, at distance a from V along
    % the two mat_c edges; the cut piece goes to mat_d.
    pc = unique(R(R(:,3) == mat_c, 4)); pd = unique(R(R(:,3) == mat_d, 4));
    assert(isscalar(pc) && isscalar(pd), 'cut_toe: expected one piece per material');
    rc = find(R(:,4) == pc); rd = find(R(:,4) == pd);
    P = R(rc, 1:2); Q = R(rd, 1:2);
    shared = find(ismembertol(P, Q, 1e-9, 'ByRows', true, 'DataScale', 1));
    assert(~isempty(shared), 'cut_toe: the polygons share no vertex');
    [~, m] = min(P(shared, 2)); k = shared(m); V = P(k,:);
    n = size(P, 1); A = P(mod(k-2, n) + 1, :); B = P(mod(k, n) + 1, :);
    assert(a < norm(A - V) && a < norm(B - V), 'cut_toe: cut longer than an edge');
    u1 = (A - V) / norm(A - V); u2 = (B - V) / norm(B - V);
    th = acos(dot(u1, u2));                                % wedge angle at V
    T1 = V + a * u1; T2 = V + a * u2;
    switch shape
        case 'chamfer'
            T = [T1; T2];
            label = sprintf('chamfer %.2f m', a);
        case 'fillet'
            r = a * tan(th / 2);
            C = V + r / sin(th / 2) * (u1 + u2) / norm(u1 + u2);
            a1 = atan2(T1(2) - C(2), T1(1) - C(1)); a2 = atan2(T2(2) - C(2), T2(1) - C(1));
            da = mod(a2 - a1 + pi, 2 * pi) - pi;           % minor arc, the one facing V
            phi = a1 + da * linspace(0, 1, max(2, ceil(r * abs(da) / 0.1)) + 1).';
            T = C + r * [cos(phi), sin(phi)];
            T([1 end], :) = [T1; T2];                      % exact tangent points
            label = sprintf('fillet R = %.2f m (cut %.2f m)', r, a);
        otherwise
            error('cut_toe: unknown shape ''%s'' (use ''chamfer'' or ''fillet'')', shape);
    end
    [~, j] = ismembertol(V, Q, 1e-9, 'ByRows', true, 'DataScale', 1);
    % equally oriented neighbours run along their shared edges in opposite directions
    if sign(signed_area(P)) == sign(signed_area(Q)), Tq = flipud(T); else, Tq = T; end
    Pn = [P(1:k-1,:); T; P(k+1:end,:)];
    Qn = [Q(1:j-1,:); Tq; Q(j+1:end,:)];
    chip = abs(signed_area([V; T]));
    % tolerance: regions.txt is rounded to 1e-4 m, so V is not exactly on its neighbours' lines
    assert(abs(abs(signed_area(P)) - abs(signed_area(Pn)) - chip) < 1e-3 && ...
           abs(abs(signed_area(Qn)) - abs(signed_area(Q)) - chip) < 1e-3, ...
           'cut_toe: cut piece not moved consistently');
    fprintf('Toe %s at (%.3f, %.3f): wedge %.1f deg, %.2f m^2 to the debris\n', ...
        label, V(1), V(2), rad2deg(th), chip);
    R([rc; rd], :) = [];
    R = [R; Pn, repmat([mat_c, pc], size(Pn, 1), 1); Qn, repmat([mat_d, pd], size(Qn, 1), 1)];
end

function s = signed_area(P)
    s = 0.5 * sum(P(:,1) .* circshift(P(:,2), -1) - circshift(P(:,1), -1) .* P(:,2));
end

function id = material_at(x, y, material_regions)
    % Material of each point (x(i), y(i)); 0 if it lies in no region
    id = zeros(size(x));
    for k = 1:numel(material_regions)
        R = material_regions(k);
        id(inpolygon(x, y, R.domain.Borders.X, R.domain.Borders.Y)) = R.material;
    end
end

function d = distance_to_segment(x, y, p_start, p_end)
    % Distance of each point (x(i), y(i)) from the straight segment p_start-p_end.
    % x, y      : column vectors of coordinates
    % p_start   : [x1 y1] first endpoint of the segment
    % p_end     : [x2 y2] second endpoint of the segment
    % d         : column vector, d(i) = dist((x(i),y(i)), segment)
    %
    % The projection parameter t is clamped to [0,1], so points beyond the
    % endpoints measure the distance from the endpoint (rounded crack tip),
    % not from the infinite line.

    vx = p_end(1) - p_start(1);
    vy = p_end(2) - p_start(2);
    len2 = vx^2 + vy^2;

    if len2 < eps
        % Degenerate segment: distance from the single point p_start
        d = sqrt((x - p_start(1)).^2 + (y - p_start(2)).^2);
        return
    end

    % Parametric projection of each point onto the (infinite) line
    t = ((x - p_start(1)) * vx + (y - p_start(2)) * vy) / len2;

    % Clamp to the segment
    t = min(max(t, 0), 1);

    % Closest point on the segment and its distance
    cx = p_start(1) + t * vx;
    cy = p_start(2) + t * vy;

    d = sqrt((x - cx).^2 + (y - cy).^2);
end

function d = distance_to_polyline(x, y, P)
    % Distance of each point (x(i), y(i)) from the open polyline with vertices P.
    % P : n-by-2 [x y], consecutive rows joined by straight segments
    d = inf(size(x));
    for k = 1:size(P, 1) - 1
        d = min(d, distance_to_segment(x, y, P(k,:), P(k+1,:)));
    end
end
