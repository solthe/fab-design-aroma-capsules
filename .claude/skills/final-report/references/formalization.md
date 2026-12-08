# Formalizing the technical details

The instructor asks the report to formalize the design, the design space, the mapping to performance
(simulation), the performance metrics, the optimization or inverse design, and the sim-to-real gap if any, and
to give every algorithm as pseudocode. Formal means: every quantity is a named symbol with a type and units,
defined once; every relation is an equation; nothing is left to "we use FEA to evaluate the design".

Use these as patterns and replace them with your project's objects. Keep one symbol per concept across all
sections (x for a design, X for the design space, f for the performance vector, J for the objective).

## Design and representation

    A design is a vector of $n$ continuous and $m$ integer parameters,
    \begin{equation}
      \mathbf{x} = (x_1, \dots, x_n, z_1, \dots, z_m) \in \mathbb{R}^n \times \mathbb{Z}^m ,
    \end{equation}
    and the representation maps it to a geometry $\Omega(\mathbf{x}) \subset \mathbb{R}^2$ (here, the union of
    the bars of the truss, each a rectangle of thickness $t_i(\mathbf{x})$ along the segment $[\mathbf{p}_i, \mathbf{q}_i]$).

Other representations, same idea: a graph $G = (V, E)$ with node positions $\mathbf{p}_v$ and edge attributes; a
voxel or density field $\rho : \{1..N\} \to [0, 1]$; a signed distance function $\phi_{\mathbf{x}} : \mathbb{R}^3
\to \mathbb{R}$ with $\Omega = \{\mathbf{p} : \phi_{\mathbf{x}}(\mathbf{p}) \le 0\}$; a program or grammar
derivation; a latent code $\mathbf{z} \in \mathbb{R}^d$ with a decoder $D(\mathbf{z})$. State what it can express,
what it cannot, whether every $\mathbf{x}$ gives a valid design, and whether $\Omega$ is differentiable in $\mathbf{x}$.

## Design space

    \begin{equation}
      \mathcal{X} = \bigl\{ \mathbf{x} : \mathbf{l} \le \mathbf{x} \le \mathbf{u},\;
        z_1 \in \{1, \dots, 6\},\; m(\mathbf{x}) \le m_{\max} \bigr\}
    \end{equation}

Give the bounds in a table (symbol, meaning, range, units, why this range), the dimension, how designs are sampled
(uniform, Sobol, from a dataset), and the fraction of samples that are feasible.

## Mapping to performance (simulation)

    The performance of a design is $\mathbf{f}(\mathbf{x}) = M\bigl(\mathbf{u}(\mathbf{x})\bigr) \in \mathbb{R}^k$,
    where $\mathbf{u}$ solves the discretized linear elasticity problem on $\Omega(\mathbf{x})$,
    \begin{equation}
      \mathbf{K}(\mathbf{x})\, \mathbf{u} = \mathbf{F}, \qquad
      \mathbf{K}(\mathbf{x}) = \sum_{e} E_e(\mathbf{x})\, \mathbf{K}_e^0 ,
    \end{equation}
    with $60 \times 20$ bilinear elements, plane stress, $\nu = 0.3$ ...

Say which physics, which discretization (element type, mesh size), the boundary conditions and loads, the solver,
and how the mapping was checked (mesh convergence, an analytic case, a reference solver, measurements), with the
numbers. For a learned surrogate $\hat{\mathbf{f}}_\theta(\mathbf{x})$: the training set (size, how sampled, which
simulator), the model, the loss, the held-out error in the units of $\mathbf{f}$, and the region where it is valid.
For measurements: the model of the noise, $\tilde{f}(\mathbf{x}) = f(\mathbf{x})(1 + \varepsilon)$,
$\varepsilon \sim \mathcal{N}(0, \sigma^2)$, with $\sigma$ measured from repeats.

## Performance metrics

    \begin{equation}
      d(\mathbf{x}) = \mathbf{F}^\top \mathbf{u}(\mathbf{x}), \qquad
      m(\mathbf{x}) = \frac{|\Omega(\mathbf{x})|}{|D|}
    \end{equation}

Each metric with its formula and units. Then the objective and the constraints. With several objectives, write the
combination: a weighted sum $J = \sum_i w_i f_i$ (and how the weights were chosen), an $\varepsilon$-constraint, or
the Pareto set $\mathcal{P} = \{\mathbf{x} \in \mathcal{X} : \nexists\, \mathbf{x}' \in \mathcal{X},\ \mathbf{f}(\mathbf{x}') \preceq \mathbf{f}(\mathbf{x}),\ \mathbf{f}(\mathbf{x}') \ne \mathbf{f}(\mathbf{x})\}$.

## Optimization or inverse design

The problem, then the method:

    \begin{equation}
      \mathbf{x}^\star = \operatorname*{arg\,min}_{\mathbf{x} \in \mathcal{X}} d(\mathbf{x})
      \quad \text{subject to} \quad m(\mathbf{x}) \le 0.30, \quad \text{with at most } N = 40 \text{ evaluations.}
    \end{equation}

Method patterns (state the one you used, with its formulas and settings):
- Gradient-based: the gradient $\partial J / \partial \mathbf{x}$ and how it is computed (adjoint:
  $\mathbf{K}^\top \boldsymbol{\lambda} = \partial J / \partial \mathbf{u}$, then
  $\mathrm{d}J/\mathrm{d}\mathbf{x} = \partial J/\partial \mathbf{x} - \boldsymbol{\lambda}^\top \partial(\mathbf{K}\mathbf{u})/\partial \mathbf{x}$;
  or automatic differentiation), the update rule (optimality criteria, MMA, Adam with its step size), the stopping rule.
- Bayesian optimization: the surrogate (Gaussian process with kernel $k$, its hyperparameters), the acquisition
  function written out (for example
  $\mathrm{EI}(\mathbf{x}) = \mathbb{E}\left[\max\left(0, f^\ast - f(\mathbf{x})\right)\right]$), the initial design, the batch size, the budget.
- Evolutionary or sampling methods: population, operators, selection, budget.
- Generative inverse design: the model $p_\theta(\mathbf{x} \mid \mathbf{c})$, the conditioning $\mathbf{c}$ (target
  performance), how samples are filtered and verified.

### Pseudocode (required for every algorithm)
High level: named steps, one idea per line, no library calls. With the template's `algorithm` and
`algpseudocode` packages:

    \begin{algorithm}[t]
      \caption{Bayesian optimization of the truss with a budget of $N$ tests}
      \label{alg:bo}
      \begin{algorithmic}[1]
        \Require candidate pool $P \subset \mathcal{X}$, budget $N$, number of initial tests $n_0$
        \Ensure the recommended design $\hat{\mathbf{x}}$
        \State $D \gets$ test the first $n_0$ Sobol designs in $P$
        \For{$t = n_0 + 1, \dots, N$}
          \State fit a Gaussian process to $D$ (inputs normalized, outputs $-\log d$ standardized)
          \State $\mathbf{x}_t \gets \operatorname*{arg\,max}_{\mathbf{x} \in P \setminus D} \mathrm{EI}(\mathbf{x})$
          \State $y_t \gets$ build and test $\mathbf{x}_t$; \quad $D \gets D \cup \{(\mathbf{x}_t, y_t)\}$
        \EndFor
        \State \Return the tested design with the largest posterior mean
      \end{algorithmic}
    \end{algorithm}

Refer to it in the text ("Algorithm~\ref{alg:bo}"). Give the generation of the dataset, the training of a
surrogate, or a custom simulation step their own pseudocode when the report relies on them.

## Sim-to-real gap

    \begin{equation}
      \delta(\mathbf{x}) = f_{\text{real}}(\mathbf{x}) - f(\mathbf{x})
    \end{equation}

List the sources (fabrication tolerances, material variation, contact and friction, boundary conditions,
unmodeled physics, sensor noise), estimate each one's size (from a sensitivity study: perturb the thicknesses by
the printer's tolerance and re-simulate; from data sheets; from the literature, cited), and say whether the ranking
of designs could change. If something was built and measured, give measured against predicted. If the project
has no physical counterpart, say so in one sentence.
