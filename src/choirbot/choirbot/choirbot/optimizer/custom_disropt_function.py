
import numpy as np
import warnings
from typing import Union
from disropt.functions.abstract_function import AbstractFunction
from disropt.functions.utilities import check_input
from disropt.utils.utilities import is_pos_def, is_semi_pos_def
import autograd.numpy as anp

class Cos(AbstractFunction):
    """Cos function (elementwise)

    .. math::

        f(x)=\\cos(x)

    with :math:`x: \\mathbb{R}^{n}`.

    Args:
        fn (AbstractFunction): input function

    Raises:
        TypeError: input must be a AbstractFunction object
    """

    def __init__(self, fn: AbstractFunction):
        if not isinstance(fn, AbstractFunction):
            raise TypeError("Input must be a AbstractFunction object")

        if not fn.is_differentiable:
            warnings.warn(
                'Composition with a nondifferentiable function will lead to an\
                    error when asking for a subgradient')
        else:
            self.differentiable = True

        self.fn = fn

        self.input_shape = fn.input_shape
        self.output_shape = fn.output_shape
        self.affine = False
        self.quadratic = False
        super().__init__()

    def _expression(self):
        expression = 'Cos({})'.format(self.fn._expression())
        return expression 

    def _to_cvxpy(self):
        import cvxpy as cvx
        return cvx.cos(self.fn._to_cvxpy())
    
    def _extend_variable(self, n_var, axis, pos):
        return Cos(self.fn._extend_variable(n_var, axis, pos))

    @check_input
    def eval(self, x: np.ndarray) -> np.ndarray:
        return anp.cos(self.fn.eval(x)).reshape(self.output_shape)

    @check_input
    def _alternative_jacobian(self, x: np.ndarray, **kwargs) -> np.ndarray:
        warnings.simplefilter("error")
        if not self.fn.is_differentiable:
            warnings.warn("Composition of non affine functions. The Jacobian may be not correct.")

        # (1)/(fn(x)) @ \Jac fn(x) 
        val = self.fn.eval(x).flatten()
        
        try:
            p1 = np.diag(-np.sin(val))
        except RuntimeWarning:
            # check for overflows
            p1 = np.diag(val)
            for idx, value in enumerate(val):
                if value > 600:
                    p1[idx, idx] = 0
                else:
                    p1[idx, idx] = -np.sin(val)

        p2 = self.fn.jacobian(x, **kwargs)
        return p1 @ p2

class Sin(AbstractFunction):
    """Sin function (elementwise)

    .. math::

        f(x)=\\sin(x)

    with :math:`x: \\mathbb{R}^{n}`.

    Args:
        fn (AbstractFunction): input function

    Raises:
        TypeError: input must be a AbstractFunction object
    """

    def __init__(self, fn: AbstractFunction):
        if not isinstance(fn, AbstractFunction):
            raise TypeError("Input must be a AbstractFunction object")

        if not fn.is_differentiable:
            warnings.warn(
                'Composition with a nondifferentiable function will lead to an\
                    error when asking for a subgradient')
        else:
            self.differentiable = True

        self.fn = fn

        self.input_shape = fn.input_shape
        self.output_shape = fn.output_shape
        self.affine = False
        self.quadratic = False
        super().__init__()

    def _expression(self):
        expression = 'Sin({})'.format(self.fn._expression())
        return expression 

    def _to_cvxpy(self):
        import cvxpy as cvx
        return cvx.sin(self.fn._to_cvxpy())
    
    def _extend_variable(self, n_var, axis, pos):
        return Sin(self.fn._extend_variable(n_var, axis, pos))

    @check_input
    def eval(self, x: np.ndarray) -> np.ndarray:
        return anp.sin(self.fn.eval(x)).reshape(self.output_shape)

    @check_input
    def _alternative_jacobian(self, x: np.ndarray, **kwargs) -> np.ndarray:
        warnings.simplefilter("error")
        if not self.fn.is_differentiable:
            warnings.warn("Composition of non affine functions. The Jacobian may be not correct.")

        # (1)/(fn(x)) @ \Jac fn(x) 
        val = self.fn.eval(x).flatten()
        
        try:
            p1 = np.diag(np.cos(val))
        except RuntimeWarning:
            # check for overflows
            p1 = np.diag(val)
            for idx, value in enumerate(val):
                if value > 600:
                    p1[idx, idx] = 0
                else:
                    p1[idx, idx] = np.cos(val)

        p2 = self.fn.jacobian(x, **kwargs)
        return p1 @ p2


class CartesianTransform(AbstractFunction):
    """Polar transformation function (elementwise)

    .. math::

        x = [\\rho, \\theta].T

        f(x)=\\rho \\begin{bmatrix} \\cos(\\theta) \\\\ \\sin(\\theta) \\end{bmatrix}

    with :math:`x: \\mathbb{R}^{2}`.

    Args:
        fn (AbstractFunction): input function

    Raises:
        TypeError: input must be a AbstractFunction object
    """

    def __init__(self, fn: AbstractFunction, center: np.ndarray = None):
        if not isinstance(fn, AbstractFunction):
            raise TypeError("Input must be a AbstractFunction object")
        if fn.output_shape[0] != 2:
            raise ValueError("Dimension mismatch. AbstractFunction must have shape (2,1)")
        
        if center is not None:
            if not isinstance(center, np.ndarray):
                raise TypeError("Second argument must be a numpy.ndarray")
            if center.shape != (2,1):
                raise ValueError(
                    "Dimension mismatch. Input matrix must have shape (2,1)")
        else:
            center = np.zeros((2,1))
        if not fn.is_differentiable:
            warnings.warn(
                'Composition with a nondifferentiable function will lead to an\
                    error when asking for a subgradient')
        else:
            self.differentiable = True

        self.fn = fn
        self.center = center

        self.input_shape = fn.input_shape
        self.output_shape = fn.output_shape
        self.affine = False
        self.quadratic = False
        super().__init__()

    def _expression(self):
        expression = 'CartesianTransform({})'.format(self.fn._expression())
        return expression 

    def _to_cvxpy(self):
        raise NotImplementedError("CartesianTransform is not implemented in cvxpy yet")
    
    def _extend_variable(self, n_var, axis, pos):
        raise NotImplementedError("CartesianTransform._extend_variable() is not implemented yet")

    @check_input
    def eval(self, x: np.ndarray) -> np.ndarray:
        rho = anp.array([[1],[0]]).T @ self.fn.eval(x)
        theta = anp.array([[0],[1]]).T @ self.fn.eval(x)
        return rho * anp.array([[anp.cos(theta)+self.center[0,0]],[anp.sin(theta)+self.center[1,0]]]).reshape(self.output_shape)

    @check_input
    def _alternative_jacobian(self, x: np.ndarray, **kwargs) -> np.ndarray:
        warnings.simplefilter("error")
        if not self.fn.is_differentiable:
            warnings.warn("Composition of non affine functions. The Jacobian may be not correct.")

        # (1)/(fn(x)) @ \Jac fn(x) 
        rho = (np.array([[1],[0]]) @ self.fn.eval(x)).flatten()
        theta = (np.array([[0],[1]]) @ self.fn.eval(x)).flatten()
        try:
            p1 = np.array([[np.cos(theta), - rho*np.sin(theta)],
                           [np.sin(theta),   rho*np.cos(theta)]])
        except RuntimeWarning:
            raise ValueError("CartesianTransform raises RuntimeWarning")
            # check for overflows

        p2 = self.fn.jacobian(x, **kwargs)
        return p1 @ p2
    
class CosSin(AbstractFunction):
    """
    Abstract function to get \sum sin and \sum cos of agents (elementwise)

    .. math::

        x = [\\rho, \\theta].T

        f(x)= \\begin{bmatrix} \\cos(\\theta) \\\\ \\sin(\\theta) \\end{bmatrix}

    with :math:`x: \\mathbb{R}^{2}`.

    Args:
        fn (AbstractFunction): input function

    Raises:
        TypeError: input must be a AbstractFunction object
    """

    def __init__(self, fn: AbstractFunction):
        if not isinstance(fn, AbstractFunction):
            raise TypeError("Input must be a AbstractFunction object")

        if not fn.is_differentiable:
            warnings.warn(
                'Composition with a nondifferentiable function will lead to an\
                    error when asking for a subgradient')
        else:
            self.differentiable = True

        self.fn = fn
        self.input_shape = fn.input_shape
        self.output_shape = (2,1)
        self.affine = False
        self.quadratic = False
        super().__init__()

    def _expression(self):
        expression = 'CosSin({})'.format(self.fn._expression())
        return expression 

    def _to_cvxpy(self):
        raise NotImplementedError("CosSin is not implemented in cvxpy yet")
    
    def _extend_variable(self, n_var, axis, pos):
        raise NotImplementedError("CosSin._extend_variable() is not implemented yet")

    @check_input
    def eval(self, x: np.ndarray) -> np.ndarray:
        theta = anp.array([[0],[1]]).T @ self.fn.eval(x)
        return anp.array([[anp.cos(theta)],[anp.sin(theta)]]).reshape(self.output_shape)

    @check_input
    def _alternative_jacobian(self, x: np.ndarray, **kwargs) -> np.ndarray:
        warnings.simplefilter("error")
        if not self.fn.is_differentiable:
            warnings.warn("Composition of non affine functions. The Jacobian may be not correct.")

        # (1)/(fn(x)) @ \Jac fn(x) 
        theta = (np.array([[0],[1]]) @ self.fn.eval(x)).flatten()
        try:
            p1 = np.array([[0.0, - np.sin(theta)],
                           [0.0,   np.cos(theta)]])
        except RuntimeWarning:
            raise ValueError("CosSin raises RuntimeWarning")

        p2 = self.fn.jacobian(x, **kwargs)
        return p1 @ p2


class XYTheta(AbstractFunction):
    """
    Abstract function to get the barycenter of agents (elementwise)

    .. math::

        x = [\\rho, \\theta].T

        f(x)= \\begin{bmatrix} \\rho * \\cos(\\theta) + b[0] \\\\  \\rho * \\sin(\\theta) + b[1] \\\\ \\theta \\end{bmatrix}

    with :math:`x: \\mathbb{R}^{2}`.

    Args:
        fn (AbstractFunction): input function

    Raises:
        TypeError: input must be a AbstractFunction object
    """

    def __init__(self, fn: AbstractFunction, center: np.ndarray = None):
        if not isinstance(fn, AbstractFunction):
            raise TypeError("Input must be a AbstractFunction object")
        if center is not None:
            if not isinstance(center, np.ndarray):
                raise TypeError("Second argument must be a numpy.ndarray")
            if center.shape != (2,1):
                raise ValueError(
                    "Dimension mismatch. Input matrix must have shape (2,1)")
        else:
            center = np.zeros((2,1))

        if not fn.is_differentiable:
            warnings.warn(
                'Composition with a nondifferentiable function will lead to an\
                    error when asking for a subgradient')
        else:
            self.differentiable = True

        self.fn = fn
        self.center = center

        self.input_shape = fn.input_shape
        self.output_shape = (3,1)
        self.affine = False
        self.quadratic = False
        super().__init__()

    def _expression(self):
        expression = 'XYTheta({})'.format(self.fn._expression())
        return expression 

    def _to_cvxpy(self):
        raise NotImplementedError("XYTheta is not implemented in cvxpy yet")
    
    def _extend_variable(self, n_var, axis, pos):
        raise NotImplementedError("XYTheta._extend_variable() is not implemented yet")

    @check_input
    def eval(self, x: np.ndarray) -> np.ndarray:
        rho = anp.array([[1],[0]]).T @ self.fn.eval(x)
        theta = anp.array([[0],[1]]).T @ self.fn.eval(x)
        return anp.array([[rho*anp.cos(theta)+self.center[0,0]],[rho*anp.sin(theta)+self.center[1,0]],[theta]]).reshape(self.output_shape)

    @check_input
    def _alternative_jacobian(self, x: np.ndarray, **kwargs) -> np.ndarray:
        warnings.simplefilter("error")
        if not self.fn.is_differentiable:
            warnings.warn("Composition of non affine functions. The Jacobian may be not correct.")

        # (1)/(fn(x)) @ \Jac fn(x) 
        rho = (np.array([[1],[0]]) @ self.fn.eval(x)).flatten()
        theta = (np.array([[0],[1]]) @ self.fn.eval(x)).flatten()
        try:
            p1 = np.array([[np.cos(theta), - rho*np.sin(theta)],
                           [np.sin(theta),   rho*np.cos(theta)],
                           [     0.0     ,          1.0  ]])
        except RuntimeWarning:
            raise ValueError("XYTheta raises RuntimeWarning")
            # check for overflows

        p2 = self.fn.jacobian(x, **kwargs)
        return p1 @ p2
