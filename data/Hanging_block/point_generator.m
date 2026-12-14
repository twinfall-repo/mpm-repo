%% MPM Material Point Generator - Hanging block
% Block hanging from a ceiling by a short neck, small crack at the junction, loaded by its own weight
%clear; clc;

%% =============================================================================
%%                              CONFIGURATION
%% =============================================================================

script_dir = fileparts(mfilename('fullpath'));

% Geometry [m], all multiples of cell_size so that every edge is a grid line
ceiling_width     = 3;
ceiling_thickness = 0.5;
neck_width        = 1;
neck_height       = 0.2;    % short, so that only the junction is overloaded
block_width       = 2;
block_length      = 2;
fall_height       = 0.5;    % empty space between the block and the floor (y = 0)

cell_size = 1/80;
gauss_points = 2;          % Gauss points in 1D formula

y_block    = fall_height + block_length;             % top of the block
y_junction = y_block + neck_height;                  % neck-ceiling junction
x_neck     = (ceiling_width - neck_width) / 2;       % left side of the neck
x_block    = (ceiling_width - block_width) / 2;      % left side of the block

% Domain = union of three rectangles (center, size); its outline is closed for plotting
rect = @(c, s) polyshape(c(1) + s(1)/2*[-1 1 1 -1], c(2) + s(2)/2*[-1 -1 1 1]);
HangingDomain = union([rect([ceiling_width/2, y_junction + ceiling_thickness/2], [ceiling_width, ceiling_thickness]), ...
                       rect([ceiling_width/2, y_block + neck_height/2], [neck_width, neck_height]), ...
                       rect([ceiling_width/2, fall_height + block_length/2], [block_width, block_length])]);
border_x = HangingDomain.Vertices([1:end, 1], 1);
border_y = HangingDomain.Vertices([1:end, 1], 2);

% Material properties (E, sigma_c in kN/m^2, rho in t/m^3)
% sigma_c is used only by the 'threshold' seeding (see CRACK below).
% sigma_c from psi_c = Gc/(4*l0): with zeta = 1 the
% level-2 reaction zeta*(H/psi_c - 1) has the AT2 slope 4*l0*H/Gc. Gc 0.048, l0 3/80 m
% give psi_c = 0.32 kN/m^2 and sigma_c = sqrt(2*E*psi_c) = 253 kN/m^2
MATERIAL = struct(...
    'chalk', struct('E', 1e5, 'nu', 0.24, 'rho', 1.7, 'sigma_c', 253));

% Strongly imposed boundary conditions (on grid nodes)
% top = upper face of the ceiling, left/right = its lateral faces, bottom = floor
BOUNDARY_S = struct('fix_top_x', true, 'fix_top_y', true, ...
    'fix_left_x', true, 'fix_right_x', true, ...
    'fix_bottom_x', true, 'fix_bottom_y', true);

% Phase field parameters (for fracture mechanics) G is kN/m
% energy_release = Gc_I; Gc_II = GcII_over_GcI*Gc_I (1 = single-Gc model)
PHASE_FIELD = struct('length_scale', 3*cell_size, 'degradation', 0, 'energy_release', 4.8e-2, ...
    'GcII_over_GcI', 1);

% Pre-existing crack induced by an initial history field along a polyline,
% s(x) = 1 - d(x)/l0 for d(x) <= l0 (d = distance from CRACK.points), H_0 = 0 elsewhere:
%   seeding 'at2'      : H_0 = B*Gc/(4*l0)*s             (the AT2 model of this code)
%   seeding 'threshold': H_0 = psi_c*(1 + B*s/zeta)      (only for a tensile-stress-threshold
%                        driver, not in this version of the code)
% Both give c_min ~ 1/(1+B) on the crack line.
CRACK = struct('enabled', true, 'B', 1e2, 'seeding', 'at2', 'zeta', 1);
crack_length   = 0.4;      % m, from the left corner of the neck-ceiling junction
crack_tilt_deg = 0;        % deg from horizontal, >0 = tip towards the ceiling
% n-by-2 [x y], vertices in order along the crack
CRACK.points = [x_neck, y_junction; ...
                x_neck + crack_length*cosd(crack_tilt_deg), y_junction + crack_length*sind(crack_tilt_deg)];

g=-9.81;                                % m/s^2

% The solver computes the body force as M_p*b_p, so b_p is an acceleration.
% In the kN-m system used for E and Gc, mass is in t (= kN*s^2/m): rho in t/m^3
% and g in m/s^2 give rho*g directly in kN/m^3 (= -16.677), with no conversion.

%% =============================================================================
%%                           COMPUTATION
%% =============================================================================
if any(abs(rem([x_neck, x_block, neck_width, neck_height, block_width, ceiling_width, ceiling_thickness, block_length, fall_height] ...
        / cell_size + 0.5, 1) - 0.5) > 1e-6)
    error('The geometry must be a multiple of cell_size');
end

figure
plot(HangingDomain)
axis equal

DOMAIN.max_x=max(border_x);
DOMAIN.min_x=min(border_x);

DOMAIN.max_y=max(border_y);
DOMAIN.min_y=min(border_y);

% Setup computational grid: from the floor to the top of the ceiling
GRID = struct(...
    'min_x', 0, 'min_y', 0, ...
    'hx', cell_size, 'hy', cell_size, ...
    'Nx', round(DOMAIN.max_x / cell_size), 'Ny', round(DOMAIN.max_y / cell_size));
GRID.max_x = GRID.min_x + GRID.Nx * GRID.hx;
GRID.max_y = GRID.min_y + GRID.Ny * GRID.hy;

fprintf('Grid: %dx%d cells, cell size: %.3fx%.3f m, extent [0, %.2f] x [0, %.2f] m\n', ...
    GRID.Nx, GRID.Ny, GRID.hx, GRID.hy, GRID.max_x, GRID.max_y);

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
xc = ((1:GRID.Nx) - 0.5) * cell_size;
yc = ((1:GRID.Ny) - 0.5) * cell_size;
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
inside = inpolygon(mat_points(:,1), mat_points(:,2), border_x, border_y);
mat_points    = mat_points(inside, :);
gauss_weights = gauss_weights(inside);

NP = size(mat_points, 1);
area_hanging = neck_width*neck_height + block_width*block_length;
area_exact = ceiling_width*ceiling_thickness + area_hanging;
fprintf('Generated %d material points, area %.4f m^2 (exact %.4f)\n', NP, sum(gauss_weights), area_exact);
if abs(sum(gauss_weights) - area_exact) > 1e-8
    error('The particle volumes do not add up to the area of the domain');
end
fprintf('Weight of neck and block: %.2f kN/m, mean stress at the junction: %.2f kPa\n', ...
    -MATERIAL.chalk.rho*g*area_hanging, -MATERIAL.chalk.rho*g*area_hanging/neck_width);

% Initial history field from the crack
H_init = zeros(NP, 1);
if CRACK.enabled
    if size(CRACK.points, 1) < 2 || size(CRACK.points, 2) ~= 2
        error('CRACK.points must be an n-by-2 [x y] array with n >= 2');
    end

    % Distance of every material point from the crack polyline
    d_crack = distance_to_polyline(mat_points(:,1), mat_points(:,2), CRACK.points);

    l0 = PHASE_FIELD.length_scale;
    Gc = PHASE_FIELD.energy_release;

    in_band = d_crack <= l0;
    s_band = 1 - d_crack(in_band) / l0;
    switch CRACK.seeding
        case 'at2'
            H_init(in_band) = CRACK.B * Gc / (4 * l0) * s_band;
        case 'threshold'
            psi_c = MATERIAL.chalk.sigma_c^2 / (2 * MATERIAL.chalk.E);
            H_init(in_band) = psi_c * (1 + CRACK.B * s_band / CRACK.zeta);
        otherwise
            error('CRACK.seeding must be ''at2'' or ''threshold''');
    end

    fprintf('History-field crack (%s seeding): %d particles seeded, max H_0 = %.3e\n', ...
        CRACK.seeding, sum(in_band), max(H_init));
end

figure
scatter(mat_points(:,1), mat_points(:,2), 4, H_init, 'filled'); hold on
if CRACK.enabled
    plot(CRACK.points(:,1), CRACK.points(:,2), 'r.-');
end
axis equal; colorbar; title('Initial history field H_0');

% H = H_I + H_II; the seeded crack is pure mode I
H_I_init  = H_init;
H_II_init = zeros(NP, 1);

% Setup grid nodes and boundary conditions
x_g = GRID.min_x + GRID.hx*(0:GRID.Nx);
y_g = GRID.min_y + GRID.hy*(0:GRID.Ny);
[Xg, Yg] = meshgrid(x_g, y_g);

strong_bc_x = int32(zeros((GRID.Nx+1) * (GRID.Ny+1), 1));
strong_bc_y = int32(zeros((GRID.Nx+1) * (GRID.Ny+1), 1));

tol_bc = 1e-4;
top_nodes    = abs(Yg(:) - GRID.max_y) < tol_bc;
bottom_nodes = abs(Yg(:) - GRID.min_y) < tol_bc;
left_nodes   = abs(Xg(:) - GRID.min_x) < tol_bc & Yg(:) > y_junction - tol_bc;
right_nodes  = abs(Xg(:) - GRID.max_x) < tol_bc & Yg(:) > y_junction - tol_bc;

if BOUNDARY_S.fix_top_x
    strong_bc_x(top_nodes) = int32(1);
end
if BOUNDARY_S.fix_top_y
    strong_bc_y(top_nodes) = int32(1);
end
if BOUNDARY_S.fix_left_x
    strong_bc_x(left_nodes) = int32(1);
end
if BOUNDARY_S.fix_right_x
    strong_bc_x(right_nodes) = int32(1);
end
if BOUNDARY_S.fix_bottom_x
    strong_bc_x(bottom_nodes) = int32(1);
end
if BOUNDARY_S.fix_bottom_y
    strong_bc_y(bottom_nodes) = int32(1);
end

fprintf('Strong BCs: %d top, %d bottom, %d left, %d right nodes\n', ...
    sum(top_nodes), sum(bottom_nodes), sum(left_nodes), sum(right_nodes));

figure
plot(border_x, border_y, 'k-'); hold on
plot(Xg(strong_bc_x==1), Yg(strong_bc_x==1), 'rs', 'MarkerSize', 5);
plot(Xg(strong_bc_y==1), Yg(strong_bc_y==1), 'b.', 'MarkerSize', 5);
axis equal; title('Nodes with strong BCs (red x, blue y)');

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
        "rho_p", MATERIAL.chalk.rho*ones(NP,1), ...
        "V_p", gauss_weights, ...
        "M_p", MATERIAL.chalk.rho * gauss_weights, ...
        "Young_p", MATERIAL.chalk.E*ones(NP,1), ...
        "Poisson_p", MATERIAL.chalk.nu*ones(NP,1), ...
        "b_x_p", zeros(NP,1), ...
        "b_y_p", g*ones(NP,1), ...
        "t_x_p", zeros(NP,1), ...
        "t_y_p", zeros(NP,1), ...
        "f_ext_x_p", zeros(NP,1), ...
        "f_ext_y_p", zeros(NP,1), ...
        "ph_field_p", ones(NP,1), ...
        "ell0_p", PHASE_FIELD.length_scale * ones(NP,1), ...
        "k_p", PHASE_FIELD.degradation * ones(NP,1), ...
        "Gc_p", PHASE_FIELD.energy_release * ones(NP,1), ...
        "Gc_II_p", PHASE_FIELD.GcII_over_GcI * PHASE_FIELD.energy_release * ones(NP,1), ...
        "sigmac_p", MATERIAL.chalk.sigma_c * ones(NP,1), ...
        "H_p", H_init, ...
        "H_I_p", H_I_init, ...
        "H_II_p", H_II_init, ...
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
