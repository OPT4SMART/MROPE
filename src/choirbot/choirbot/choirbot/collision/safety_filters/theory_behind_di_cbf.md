## Safety Control
Consider a nonlinear dynamics
$$
\begin{align*}
	\dot{x}(t) = f(x(t),u(t)), \qquad x \in \mathbb{R}^{n}, \quad u \in \mathbb{R}^{m}
\end{align*}
$$
We define the safe set $\mathcal{S}$ as the $0-$ superlevel set of a function $h: \mathbb{R}^{n} \rightarrow \mathbb{R}$, with $0$ regular value, i.e.,
$$
\begin{align*}
	\mathcal{S} := \{x \in \mathbb{R}^{n} | h(x)\geq 0\}
\end{align*}
$$

**Goal**: design a feedback control law $k(x)$, $k: \mathbb{R}^{n} \rightarrow \mathbb{R}^{m}$ such that the set $\mathcal{S}$ is forward invariant.

We say $h$ to be a Control Barrier Function (CBF) if
- there exists an extended class-$\mathcal{K}$ function $\gamma: \mathbb{R} \rightarrow \mathbb{R}$
- and a feedback controller $k(x)$
such that
$$
\begin{align*}
	\frac{d}{dt}h(x(t)) + \gamma(h(x(t))) \geq 0
\end{align*}
$$
along every trajectory of the closed-loop system.

If CBF condition is satisfied for all $t\geq0$, the set \mathcal{S}  is forward invariant and asymptotically stable.

Specifically, it holds
$$
\begin{align*}
	\frac{d}{dt}h(x(t)) = \frac{\partial}{\partial x}h(x) f(x,u)
\end{align*}
$$
hence, the closed-loop is safety if, for all $t\geq0$
$$
\begin{align*}
	\frac{\partial}{\partial x}h(x) f(x,u) + \gamma(h(x(t))) \geq 0
\end{align*}
$$
which defines the set of safe inputs
$$
\begin{align*}
	K_x = \Bigl\{ u\in\mathbb{R}^m : \frac{\partial}{\partial x}h(x) f(x,u) + \gamma(h(x(t))) \geq 0 \Bigr\}
\end{align*}
$$

### Safety filters design via CBFs
Consider an input affine nonlinear dynamics
$$
\begin{align*}
	\dot{x}(t) = f(x(t)) + g(x(t))u(t), \qquad x \in \mathbb{R}^{n}, \quad u \in \mathbb{R}^{m}
\end{align*}
$$
and a desired control law $u_{ref}(x) \in \mathbb{R}^{m}$.

A safe control policy $u = k_s(x)$ can be designed as
$$
\begin{align*}
k_s(x) = &\mathop{\mathrm{argmin}}_{u \in \mathbb{R}^m} \; \| u - u_{ref}(x) \|^2
\\
&\mathrm{subj. to} \; \frac{\partial h}{\partial x}(x) \, f(x) + \frac{\partial h}{\partial x}(x) \, g(x) \, u + \gamma(h(x)) \ge 0
\end{align*}
$$
This problem is a QP in u, moreover, it admis a closed-form solution.


### Control Barrier Function design
We can design the Control Barrier Function $h(x)$ taking into account both the velocity of the obstacle and the maximum acceleration of the system based on the work done in [[1]](#1). 

We can design $h(x)$ as:
$$
\begin{align*}
    h(x) = \frac{\Delta p^\top \Delta v}{\|\Delta p\|} + \sqrt{c\;\Delta a_{max} \; (\|\Delta p\| - d_{safe})}
\end{align*}
$$
where:
- $\Delta p \in \mathbb{R}^2$ is the relative position of the robot with respect to the obstacle
- $\Delta v \in \mathbb{R}^2$ is the relative linear velocity between the robot and the obstacle
- $\Delta a_{max} \in \mathbb{R}$ is the maximum relative braking acceleration
- $c \in \mathbb{N}$ is discrete variable to scale $\Delta a_{max}$
- $d_{safe} \in \mathbb{R}$ is the safety distance from the obstacle.

## References
<a id="1">[1]</a> 
Urs Borrmann, Li Wang, Aaron Ames, Magnus Egerstedt. 
Control Barrier Certificates for Safe Swarm Behavior. 
IFAC-PapersOnLine, Elsevier, 2015.
