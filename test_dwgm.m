% % Test script for Delayed Weighted Gradient Method
% 
% % Create a small symmetric positive definite matrix A and vector b
% n = 3;
% A = [4 1 0; 1 3 1; 0 1 5];  % Symmetric positive definite matrix
% b = [1; 2; 3];              % Right-hand side vector
% 
% % Initial guess
% x0 = zeros(n, 1);
% 
% % Tolerance
% epsilon = 1e-6;
% 
% % Display problem information
% fprintf('Solving the linear system Ax = b using DWGM\n');
% fprintf('Matrix A:\n');
% disp(A);
% fprintf('Vector b:\n');
% disp(b);
% fprintf('Initial guess x0:\n');
% disp(x0);
% fprintf('Tolerance epsilon: %e\n\n', epsilon);
% 
% % Call the delayed weighted gradient method
% [x, fval] = delayed_weighted_gradient_method(A, b, x0, epsilon);
% 
% % Display results
% fprintf('\nFinal results:\n');
% fprintf('Solution x:\n');
% disp(x);
% fprintf('Function value at solution: %10.10f\n', fval);
% fprintf('Residual norm ||Ax-b||: %10.10e\n', norm(A*x-b));
% 
% % Compare with the exact solution
% x_exact = A\b;
% fprintf('\nExact solution x_exact:\n');
% disp(x_exact);
% fprintf('Error norm ||x-x_exact||: %10.10e\n', norm(x-x_exact)); 

% Test script for Delayed Weighted Gradient Method and comparison with Gradient Method

% Create a small symmetric positive definite matrix A and vector b
n = 4;
A = [20 0 0 0; 0 10 0 0; 0 0 2 0; 0 0 0 1];;  % Symmetric positive definite matrix
b = [1;1;1;1];             % Right-hand side vector

% Initial guess
x0 = zeros(n, 1);

% Tolerance
epsilon = 1e-6;

% Define the objective function and gradient for the quadratic problem
% This function handle is needed for the gradient method
quad_func = @(x) quadratic_objective(x, A, b);

% Display problem information
fprintf('Solving the linear system Ax = b using both DWGM and Gradient Method\n');
fprintf('Matrix A:\n');
disp(A);
fprintf('Vector b:\n');
disp(b);
fprintf('Initial guess x0:\n');
disp(x0);
fprintf('Tolerance epsilon: %e\n\n', epsilon);

% -------------------------------------------------------------
% Call the delayed weighted gradient method
fprintf('Running Delayed Weighted Gradient Method:\n');
tic;
[x_dwgm, fval_dwgm] = delayed_weighted_gradient_method(A, b, x0, epsilon);
time_dwgm = toc;

% -------------------------------------------------------------
% Call the gradient method
fprintf('\nRunning Gradient Method:\n');
c = 0.1; % Parameter for Armijo condition
tic;
[x_grad, fval_grad] = gradient_method(quad_func, x0, c, epsilon);
time_grad = toc;

% -------------------------------------------------------------
% Compare results
fprintf('\n==== Comparison of Results ====\n');

% DWGM results
fprintf('\nDWGM Results:\n');
fprintf('Solution from DWGM:\n');
disp(x_dwgm);
fprintf('Function value at DWGM solution: %10.10f\n', fval_dwgm);
fprintf('Residual norm ||Ax-b|| (DWGM): %10.10e\n', norm(A*x_dwgm-b));
fprintf('Execution time (DWGM): %f seconds\n', time_dwgm);

% Gradient Method results
fprintf('\nGradient Method Results:\n');
fprintf('Solution from Gradient Method:\n');
disp(x_grad);
fprintf('Function value at Gradient Method solution: %10.10f\n', fval_grad);
fprintf('Residual norm ||Ax-b|| (Gradient Method): %10.10e\n', norm(A*x_grad-b));
fprintf('Execution time (Gradient Method): %f seconds\n', time_grad);

% Compare with the exact solution
x_exact = A\b;
fprintf('\nExact solution x_exact:\n');
disp(x_exact);
fprintf('Error norm ||x_dwgm-x_exact||: %10.10e\n', norm(x_dwgm-x_exact));
fprintf('Error norm ||x_grad-x_exact||: %10.10e\n', norm(x_grad-x_exact));

% Helper function for the quadratic objective
function [fval, grad] = quadratic_objective(x, A, b)
    % Computes the quadratic objective function f(x) = (1/2)x'Ax - b'x
    % and its gradient g(x) = Ax - b
    fval = 0.5 * x' * A * x - b' * x;
    grad = A * x - b;
end 
