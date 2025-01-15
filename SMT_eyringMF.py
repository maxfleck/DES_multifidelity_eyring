import numpy as np
np.int = int
np.bool = bool
import matplotlib.pyplot as plt

from smt.applications.mfk import MFK, NestedLHS
from smt.applications.mfkpls import MFKPLS
from smt.surrogate_models import KRG, MixHrcKernelType, MixIntKernelType
from smt.utils.design_space import (
    CategoricalVariable,
    DesignSpace,
    FloatVariable,
    IntegerVariable,
    OrdinalVariable,
)


class eyringMF():
    def __init__(self, X_hi, y_hi, X_lo, y_lo, modelA, modelB):
        self.X_hi = X_hi
        self.y_hi = y_hi
        self.X_lo = X_lo
        self.y_lo = y_lo
        self.modelA = modelA
        self.modelB = modelB
        return

    def eyring_weights(self, p, x, predict_lo=False):
        T, xA = x
        T = np.atleast_2d(T).T
        if predict_lo:
            etaA, _ = self.modelA.predict_lo(T)
            etaB, _ = self.modelB.predict_lo(T)
        else:
            etaA, _ = self.modelA.predict(T)
            etaB, _ = self.modelB.predict(T)

        etaA = np.squeeze(etaA)
        etaB = np.squeeze(etaB)

        xB = 1 - xA
        A, B = p

        ey = xA*(etaA+np.log(A)) + xB*(etaB+np.log(B))
        return np.array((ey - np.log(xA*A+xB*B)))

    def error(self, p, plot=False):
        A, B = p

        ey_hi = self.eyring_weights([A, B], self.X_hi)
        ey_lo = self.eyring_weights([A, B], self.X_lo, predict_lo=True)
        T_hi = np.array(self.X_hi[0])  # .T
        T_lo = np.array(self.X_lo[0])  # .T
        x_hi = np.array(self.X_hi[1])  # .T
        x_lo = np.array(self.X_lo[1])  # .T

        y_hi = (self.y_hi - ey_hi) * T_hi*8.314
        y_lo = (self.y_lo - ey_lo) * T_lo*8.314

        if plot:
            sc = plt.scatter(x_hi[:, 1], y_hi, c=x_hi[:, 0], s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

            sc = plt.scatter(x_lo[:, 1], y_lo, c=x_lo[:, 0], s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

        self.scaler_ini(self.X_hi, y_hi)
        X_train_hi = self.scalerX_scale(self.X_hi).T
        y_train_hi = self.scalery_scale(y_hi)
        X_train_lo = self.scalerX_scale(self.X_lo).T
        y_train_lo = self.scalery_scale(y_lo)

        ds = DesignSpace([FloatVariable(-0.99, 2.0001)])
        noise0 = [0.001, 0.001]
        self.model = MFK(theta0=np.array([[0.5], [0.1]]),
                         noise0=noise0, use_het_noise=False,
                         corr="matern32", hyper_opt="Cobyla",
                         poly="constant", eval_noise=True,
                         print_training=False,
                         design_space=ds
                         )
        # self.model = MFKPLS(theta0 = np.array([[0.5],[0.1]]),
        #                noise0=noise0, use_het_noise=False,
        #                corr="squar_exp", hyper_opt="Cobyla",
        #                poly="constant", eval_noise=True,
        #                print_training=False,
        #                design_space=ds
        #                )
        # KRG(eval_noise=True, hyper_opt="Cobyla", corr="matern32" )

        # low-fidelity dataset names being integers from 0 to level-1
        self.model.set_training_values(X_train_lo, y_train_lo, name=0)
        # high-fidelity dataset without name
        self.model.set_training_values(X_train_hi, y_train_hi)

        self.model.train()
        self.p = p

        # we minimize the negative log_likelihood of the GP incorporated
        # in the model
        # gpy minimizes the objective function:
        # modelMF.model.gpy_model.objective_function()
        # ...i.e. also the -log_likelihood (dont get confused by that)
        return -self.model.optimal_rlf_value[0]

    def scaler_ini(self, X, y, ivis=2):
        self.Xmin = np.min(X, axis=1)
        self.Xmax = np.max(X, axis=1)
        # self.Xmin = np.atleast_2d( np.min(X,axis=1) ).T
        # self.Xmax = np.atleast_2d( np.max(X,axis=1) ).T
        self.ymin = np.min(y)
        self.ymax = np.max(y)

        # self.Xmin[-ivis:] = self.ymin
        # self.Xmax[-ivis:] = self.ymax
        return

    def scalerX_scale(self, X):
        X = X.T - self.Xmin
        X = X / np.abs(self.Xmax - self.Xmin)
        return X.T

    def scalerX_uscale(self, X):
        X = X*np.abs(self.Xmax - self.Xmin)
        return X + self.Xmin

    def scalery_scale(self, y):
        y = y - self.ymin
        return y / np.abs(self.ymax - self.ymin)

    def scalery_uscale(self, y):
        y = y*np.abs(self.ymax - self.ymin)
        return y + self.ymin

    def predict(self, x):
        A, B = self.p

        ey = np.squeeze(self.eyring_weights([A, B], x))
        T = np.squeeze(x[0])

        xscale = self.scalerX_scale(x).T
        gp_pred = self.model.predict_values(xscale)
        gp_std = self.model.predict_variances(xscale)
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin
        gp_pred = gp_pred / (T * 8.314)
        gp_std = gp_std / (T * 8.314)
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)

    def predict_lo(self, x):
        A, B = self.p
        ey = np.squeeze(self.eyring_weights([A, B], x))
        T = np.squeeze(x[0])
        xscale = self.scalerX_scale(x).T
        gp_pred = self.model._predict_intermediate_values(xscale, 1)
        gp_std, _ = self.model.predict_variances_all_levels(xscale)
        gp_std = gp_std[:, 0].reshape(-1, 1)
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin
        gp_pred = gp_pred / (T * 8.314)
        gp_std = gp_std / (T * 8.314)
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)

    def predict_subspace(self, x):
        xscale = self.scalerX_scale(x)
        gp_pred, gp_std = self.model.predict(xscale)

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin

        return np.squeeze(gp_pred), np.squeeze(gp_std)


class simpleMF():
    def __init__(self, X_hi, y_hi, X_lo, y_lo, switch_hilo=False):
        self.switch_hilo = switch_hilo
        if self.switch_hilo:
            self.X_hi = X_lo
            self.y_hi = y_lo
            self.X_lo = X_hi
            self.y_lo = y_hi
        else:
            self.X_hi = X_hi
            self.y_hi = y_hi
            self.X_lo = X_lo
            self.y_lo = y_lo

        self.scaler_ini(X_hi, y_hi)

        X_train_hi = self.scalerX_scale(self.X_hi)
        y_train_hi = self.scalery_scale(self.y_hi)
        X_train_lo = self.scalerX_scale(self.X_lo)
        y_train_lo = self.scalery_scale(self.y_lo)

        ds = DesignSpace([FloatVariable(0.5, 2.0001)])
        noise0 = [0.001, 0.001]
        self.model = MFK(theta0=np.array([[0.2], [0.2]]),
                         noise0=noise0, use_het_noise=False,
                         corr="matern32", hyper_opt="Cobyla",
                         poly="constant", eval_noise=True,
                         print_training=False, propagate_uncertainty=True,
                         design_space=ds
                         )
        # self.model = MFKPLS(theta0 = np.array([[0.1],[0.1]]),
        #                noise0=noise0, use_het_noise=False,
        #                corr="squar_exp", hyper_opt="Cobyla",
        #                poly="linear", eval_noise=True,
        #                print_training=False,
        #                design_space=ds
        #                )
        # KRG(eval_noise=True, hyper_opt="Cobyla", corr="matern32" )

        # low-fidelity dataset names being integers from 0 to level-1
        self.model.set_training_values(X_train_lo, y_train_lo, name=0)
        # high-fidelity dataset without name
        self.model.set_training_values(X_train_hi, y_train_hi)
        return

    def train(self):
        # train the model
        self.model.train()
        return

    def predict(self, X):
        X_scaled = self.scalerX_scale(X)
        if self.switch_hilo:
            a = self.model._predict_intermediate_values(X_scaled, 1)
            b, _ = self.model.predict_variances_all_levels(X_scaled)
            b = b[:, 0].reshape(-1, 1)
        else:
            a = self.model.predict_values(X_scaled)
            b = self.model.predict_variances(X_scaled)
        # a,b = predict_variances_all_levels(X_scaled)
        return self.scalery_uscale(a), self.scalery_uscale(b)-self.ymin

    def predict_lo(self, X):
        X_scaled = self.scalerX_scale(X)
        if self.switch_hilo:
            a = self.model.predict_values(X_scaled)
            b = self.model.predict_variances(X_scaled)
        else:
            a = self.model._predict_intermediate_values(X_scaled, 1)
            b, _ = self.model.predict_variances_all_levels(X_scaled)
            b = b[:, 0].reshape(-1, 1)
        # a = self.model.predict_values(X_scaled,)
        # b = self.model.predict_variances(X_scaled)
        # a,b = predict_variances_all_levels(X_scaled)
        return self.scalery_uscale(a), self.scalery_uscale(b)-self.ymin

    def scaler_ini(self, X, y):
        self.Xmin = np.min(X, axis=0)
        self.Xmax = np.max(X, axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        return

    def scalerX_scale(self, X):
        X = X - self.Xmin
        return X / np.abs(self.Xmax - self.Xmin)

    def scalerX_uscale(self, X):
        X = X*np.abs(self.Xmax - self.Xmin)
        return X + self.Xmin

    def scalery_scale(self, y):
        y = y - self.ymin
        return y / np.abs(self.ymax - self.ymin)

    def scalery_uscale(self, y):
        y = y*np.abs(self.ymax - self.ymin)
        return y + self.ymin
