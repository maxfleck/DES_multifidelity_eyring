import numpy
numpy.testing.Tester = False #"lalalalalal"

import numpy as np
np.int = int
np.bool = bool
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd
import scipy
import sklearn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import GPy
from emukit.model_wrappers import GPyModelWrapper
from emukit.experimental_design.experimental_design_loop import ExperimentalDesignLoop
from emukit.core import ParameterSpace, ContinuousParameter
from emukit.core.loop import UserFunctionWrapper

import emukit.multi_fidelity
from emukit.model_wrappers.gpy_model_wrappers import GPyMultiOutputWrapper
from emukit.multi_fidelity.models import GPyLinearMultiFidelityModel
from emukit.multi_fidelity.convert_lists_to_array import convert_x_list_to_array, convert_xy_lists_to_arrays


class eyringMF():
    """
    Eyring Multifidelity Gaussian Process Regression
    
    - use for mixture models
    - ...with several fidelities (experimental AND simulation)
    """      
    
    def __init__(self,X,y,modelA,modelB):
        self.X = X
        self.y = y
        self.modelA = modelA
        self.modelB = modelB
        return
    
    def eyring_weights(self,p,x):
        T,xA,_        = x
        xx = x[[0,-1],:].T
        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) )    
        
        xB = 1 - xA
        A, B   = p
        ey = xA*(etaA+np.log(A)) + xB*( etaB+np.log(B))
        return np.atleast_2d(  ( ey - np.log( xA*A+xB*B ) ) ).T

    
    def scaler_ini(self,X,y,ivis=2):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin
    
    def scalery_scale(self,y):
        y = y - self.ymin
        return y/ np.abs( self.ymax - self.ymin )
    
    def scalery_uscale(self,y):
        y = y*np.abs( self.ymax - self.ymin )
        return y + self.ymin        
    
    def error(self, p, plot=False):
        #A, B, lengthscale   = p
        A, B   = p
        x  = self.X
        
        ey = self.eyring_weights( [A,B] ,self.X.T) 
        T  = np.atleast_2d( self.X.T[0] ).T

        y  = ( self.y - ey ) *T*8.314

        p0 =  x[:,-1]==0 
        p1 =  x[:,-1]==1   
        if plot:    
            sc = plt.scatter(x[:,1], y, c=x[:,0],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

            sc = plt.scatter(x[:,1], y, c=x[:,-1],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()        
        
        
        self.scaler_ini(self.X,y)
        X_train = self.scalerX_scale(self.X)
        #X_train = X_train[:,1:]
        y_train = self.scalery_scale(y) #np.atleast_2d( self.yscaler.fit_transform(y) )
        #kernel = GPy.kern.Matern32
        kernel = GPy.kern.RBF
        kernels = []
        for _ in range(2):
            kernels.append( kernel(2) )
        lin_mf_kernel = emukit.multi_fidelity.kernels.LinearMultiFidelityKernel(kernels)
        gpy_lin_mf_model = GPyLinearMultiFidelityModel(X_train, y_train, lin_mf_kernel, 
                                                       n_fidelities=2)       
        self.model = GPyMultiOutputWrapper(gpy_lin_mf_model, 2, n_optimization_restarts=5)    
        
        noise  = 0.01
        noise1 = 0.001 # high fidelity
        #lengthscale = 2        
        self.model.gpy_model.mixed_noise.Gaussian_noise.fix(noise)
        #self.model.gpy_model.kern.Mat32.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf.lengthscale.fix(lengthscale) 
        self.model.gpy_model.mixed_noise.Gaussian_noise_1.fix(noise1)
        #self.model.gpy_model.kern.Mat32_1.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf_1.lengthscale.fix(lengthscale) 

        self.model.optimize()
        self.p = p
        
        # we minimize the negative log_likelihood of the GP incorporated in the model
        # gpy minimizes the objective function: modelMF.model.gpy_model.objective_function()
        # ...i.e. also the -log_likelihood (dont get confused by that)
        return -self.model.gpy_model.log_likelihood()
    
    def predict(self,x):
        #A, B, lengthscale   = self.p
        A, B   = self.p
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        T  = np.squeeze( x.T[0] )
        xscale = self.scalerX_scale(x)

        gp_pred, gp_std =  self.model.predict( xscale  )
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin

        gp_pred = gp_pred /(T *8.314)
        gp_std  = gp_std /(T *8.314)
        
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)
    
    def predict_subspace(self,x):     
        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin        
        
        return np.squeeze(gp_pred), np.squeeze(gp_std)

    def transform_to_subspace(self,x,y):
        A, B   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        T  = np.squeeze( x.T[0] )

        return ( y - ey ) *T*8.314 

    
class eyringMargulesMF():
    """
    Eyring Margules Multifidelity Gaussian Process Regression
    
    - use for mixture models
    - ...with several fidelities (experimental AND simulation)
    """        
    def __init__(self,X,y,modelA,modelB):
        self.X = X
        self.y = y
        self.modelA = modelA
        self.modelB = modelB

        return

    def scaler_ini(self,X,y,ivis=2):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        
        #self.Xmin[-ivis:] = self.ymin 
        #self.Xmax[-ivis:] = self.ymax 
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin 

    def scalery_scale(self,y):
        y = y - self.ymin
        self.yrange = np.abs( self.ymax - self.ymin )
        return y/ self.yrange
    
    def scalery_uscale(self,y):
        y = y*self.yrange
        return y + self.ymin        
    
    def eyring_weights(self,p,x):
        T,xA,_        = x
        xx = x[[0,-1],:].T

        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) )    

        xB = 1 - xA
        A, B   = p

        ey = xA*(etaA+np.log(A)) + xB*( etaB+np.log(B))
        return np.atleast_2d(  ( ey - np.log( xA*A+xB*B ) ) ).T
    
    
    def error(self, p, plot=False):
        #A, B, C, lengthscale   = p
        A, B, C   = p
        x  = self.X
        T,xA,_ = x.T
        xB = 1 - xA
        
        ey = self.eyring_weights( [A,B] ,self.X.T) 
        self.dGmax = np.max( ( self.y - ey ) *T*8.314*4 )
        dG = np.atleast_2d( C*self.dGmax*xA*xB ).T

        T  = np.atleast_2d( self.X.T[0] ).T

        y  = ( self.y - ey ) *T*8.314 - dG 

        if plot:    
            print( x.shape )
            sc = plt.scatter(x[:,1], y[:,0], c=x[:,0],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

            sc = plt.scatter(x[:,1], y[:,0], c=x[:,-1],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()        
        
        
        self.scaler_ini(self.X,y)
        X_train = self.scalerX_scale(self.X)

        y_train = self.scalery_scale(y) 
        #kernel = GPy.kern.Matern32
        kernel = GPy.kern.RBF
        kernels = []
        for _ in range(2):
            kernels.append( kernel(2) )
        lin_mf_kernel = emukit.multi_fidelity.kernels.LinearMultiFidelityKernel(kernels)
        gpy_lin_mf_model = GPyLinearMultiFidelityModel(X_train, y_train, lin_mf_kernel, 
                                                       n_fidelities=2)       
        self.model = GPyMultiOutputWrapper(gpy_lin_mf_model, 2, n_optimization_restarts=1)    
        
        noise  = 0.01
        noise1 = 0.001 # high fidelity
        #lengthscale = 2        
        self.model.gpy_model.mixed_noise.Gaussian_noise.fix(noise)
        #self.model.gpy_model.kern.Mat32.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf.lengthscale.fix(lengthscale) 
        self.model.gpy_model.mixed_noise.Gaussian_noise_1.fix(noise1)
        #self.model.gpy_model.kern.Mat32_1.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf_1.lengthscale.fix(lengthscale) 

        self.model.optimize()
        self.p = p
        
        # we minimize the negative log_likelihood of the GP incorporated in the model
        # gpy minimizes the objective function: modelMF.model.gpy_model.objective_function()
        # ...i.e. also the -log_likelihood (dont get confused by that)
        return -self.model.gpy_model.log_likelihood()
    
    def predict(self,x):
        #A, B, C, lengthscale   = self.p
        A, B, C   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        dG = np.squeeze( C*self.dGmax*xA*xB )
        T  = np.squeeze( x.T[0] )

        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin
        gp_pred = ( gp_pred + dG ) /(T *8.314) 
        gp_std  = gp_std /(T *8.314)
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)
    
    def predict_subspace(self,x):     
        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin        
        
        return np.squeeze(gp_pred), np.squeeze(gp_std)     

    def transform_to_subspace(self,x,y):
        A, B, C   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        dG = np.squeeze( C*self.dGmax*xA*xB )
        T  = np.squeeze( x.T[0] )

        return ( y - ey ) *T*8.314 - dG 
        
    
    
class eyringValMF():
    """
    Eyring Grunberg Nissan Multifidelity Gaussian Process Regression
    
    - use for mixture models
    - ...with several fidelities (experimental AND simulation)
    """        
    def __init__(self,X,y, X_val, y_val ,modelA,modelB):
        self.X = X
        self.y = y
        self.X_val = X_val
        self.y_val = y_val
        self.modelA = modelA
        self.modelB = modelB
        return

    def scaler_ini(self,X,y,ivis=2):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        
        #self.Xmin[-ivis:] = self.ymin 
        #self.Xmax[-ivis:] = self.ymax 
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin

    def scalery_scale(self,y):
        y = y - self.ymin
        self.yrange = np.abs( self.ymax - self.ymin )
        return y/ self.yrange
    
    def scalery_uscale(self,y):
        y = y*self.yrange
        return y + self.ymin        
    
    def eyring_weights(self,p,x):
        T,xA,_        = x
        xx = x[[0,-1],:].T

        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) )    

        xB = 1 - xA
        A, B   = p

        ey = xA*(etaA+np.log(A)) + xB*( etaB+np.log(B))
        return np.atleast_2d(  ( ey - np.log( xA*A+xB*B ) ) ).T
    
    
    def error(self, p, plot=False):
        #A, B, lengthscale   = p
        A, B   = p
        x  = self.X
        
        ey = self.eyring_weights( [A,B] ,self.X.T) 
        T  = np.atleast_2d( self.X.T[0] ).T

        y  = ( self.y - ey ) *T*8.314

        p0 =  x[:,-1]==0 
        p1 =  x[:,-1]==1   
        if plot:    
            sc = plt.scatter(x[:,1], y, c=x[:,0],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

            sc = plt.scatter(x[:,1], y, c=x[:,-1],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()        
        
        
        self.scaler_ini(self.X,y)
        X_train = self.scalerX_scale(self.X)
        #X_train = X_train[:,1:]
        y_train = self.scalery_scale(y) #np.atleast_2d( self.yscaler.fit_transform(y) )
        #kernel = GPy.kern.Matern32
        kernel = GPy.kern.RBF
        kernels = []
        for _ in range(2):
            kernels.append( kernel(2) )
        lin_mf_kernel = emukit.multi_fidelity.kernels.LinearMultiFidelityKernel(kernels)
        gpy_lin_mf_model = GPyLinearMultiFidelityModel(X_train, y_train, lin_mf_kernel, 
                                                       n_fidelities=2)       
        self.model = GPyMultiOutputWrapper(gpy_lin_mf_model, 2, n_optimization_restarts=5)    
        
        noise  = 0.01
        noise1 = 0.001 # high fidelity
        #lengthscale = 2        
        self.model.gpy_model.mixed_noise.Gaussian_noise.fix(noise)
        #self.model.gpy_model.kern.Mat32.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf.lengthscale.fix(lengthscale) 
        self.model.gpy_model.mixed_noise.Gaussian_noise_1.fix(noise1)
        #self.model.gpy_model.kern.Mat32_1.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf_1.lengthscale.fix(lengthscale) 

        self.model.optimize()
        self.p = p

        gp_pred, gp_std =  self.predict( self.X_val  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        y_val = np.squeeze( self.y_val )
        err = np.sum( (gp_pred - y_val)**2 )
        return err   
    
    def predict(self,x):
        #A, B, lengthscale   = self.p
        A, B   = self.p
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        T  = np.squeeze( x.T[0] )
        xscale = self.scalerX_scale(x)

        gp_pred, gp_std =  self.model.predict( xscale  )
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin

        gp_pred = gp_pred /(T *8.314)
        gp_std  = gp_std /(T *8.314)
        
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)
    
    def predict_subspace(self,x):     
        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin        
        
        return np.squeeze(gp_pred), np.squeeze(gp_std)
    
    def transform_to_subspace(self,x,y):
        A, B   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        T  = np.squeeze( x.T[0] )

        return ( y - ey ) *T*8.314


class eyringMargulesValMF():
    """
    Eyring Margules Multifidelity Gaussian Process Regression
    
    - use for mixture models
    - ...with several fidelities (experimental AND simulation)
    """        
    def __init__(self,X,y, X_val, y_val ,modelA,modelB):
        self.X = X
        self.y = y
        self.X_val = X_val
        self.y_val = y_val
        self.modelA = modelA
        self.modelB = modelB

        return

    def scaler_ini(self,X,y,ivis=2):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        
        #self.Xmin[-ivis:] = self.ymin 
        #self.Xmax[-ivis:] = self.ymax 
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin 

    def scalery_scale(self,y):
        y = y - self.ymin
        self.yrange = np.abs( self.ymax - self.ymin )
        return y/ self.yrange
    
    def scalery_uscale(self,y):
        y = y*self.yrange
        return y + self.ymin        
    
    def eyring_weights(self,p,x):
        T,xA,_        = x
        xx = x[[0,-1],:].T

        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) )    

        xB = 1 - xA
        A, B   = p

        ey = xA*(etaA+np.log(A)) + xB*( etaB+np.log(B))
        return np.atleast_2d(  ( ey - np.log( xA*A+xB*B ) ) ).T
    
    
    def error(self, p, plot=False):
        #A, B, C, lengthscale   = p
        A, B, C   = p
        x  = self.X
        T,xA,_ = x.T
        xB = 1 - xA
        
        ey = self.eyring_weights( [A,B] ,self.X.T) 
        self.dGmax = np.max( ( self.y - ey ) *T*8.314 *4 )
        #print("dGmax:",self.dGmax)
        dG = np.atleast_2d( C*self.dGmax*xA*xB ).T

        T  = np.atleast_2d( self.X.T[0] ).T

        y  = ( self.y - ey ) *T*8.314 - dG 

        if plot:    
            print( x.shape )
            sc = plt.scatter(x[:,1], y[:,0], c=x[:,0],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()

            sc = plt.scatter(x[:,1], y[:,0], c=x[:,-1],s=16)
            plt.colorbar(sc)
            plt.show()
            plt.close()        
        
        
        self.scaler_ini(self.X,y)
        X_train = self.scalerX_scale(self.X)

        y_train = self.scalery_scale(y) 
        #kernel = GPy.kern.Matern32
        kernel = GPy.kern.RBF
        kernels = []
        for _ in range(2):
            kernels.append( kernel(2) )
        lin_mf_kernel = emukit.multi_fidelity.kernels.LinearMultiFidelityKernel(kernels)
        gpy_lin_mf_model = GPyLinearMultiFidelityModel(X_train, y_train, lin_mf_kernel, 
                                                       n_fidelities=2)       
        self.model = GPyMultiOutputWrapper(gpy_lin_mf_model, 2, n_optimization_restarts=1)    
        
        noise  = 0.01
        noise1 = 0.001 # high fidelity
        #lengthscale = 2        
        self.model.gpy_model.mixed_noise.Gaussian_noise.fix(noise)
        #self.model.gpy_model.kern.Mat32.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf.lengthscale.fix(lengthscale) 
        self.model.gpy_model.mixed_noise.Gaussian_noise_1.fix(noise1)
        #self.model.gpy_model.kern.Mat32_1.lengthscale.fix( lengthscale ) 
        #self.model.gpy_model.kern.rbf_1.lengthscale.fix(lengthscale) 

        self.model.optimize()
        self.p = p
        
        gp_pred, gp_std =  self.predict( self.X_val  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        y_val = np.squeeze( self.y_val )
        err = np.sum( (gp_pred - y_val)**2 )
        return err   
    
    def predict(self,x):
        #A, B, C, lengthscale   = self.p
        A, B, C   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        dG = np.squeeze( C*self.dGmax*xA*xB )
        T  = np.squeeze( x.T[0] )

        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )
        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)
        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin
        gp_pred = ( gp_pred + dG ) /(T *8.314) 
        gp_std  = gp_std /(T *8.314)
        return np.squeeze(gp_pred+ey), np.squeeze(gp_std)
    
    def predict_subspace(self,x):     
        xscale = self.scalerX_scale(x)
        gp_pred, gp_std =  self.model.predict( xscale  )

        gp_pred = np.squeeze(gp_pred)
        gp_std = np.squeeze(gp_std)

        gp_pred = self.scalery_uscale(gp_pred)
        gp_std = self.scalery_uscale(gp_std) - self.ymin        
        
        return np.squeeze(gp_pred), np.squeeze(gp_std)    
    
    def transform_to_subspace(self,x,y):
        A, B, C   = self.p
        T,xA,_        = x.T
        xB = 1 - xA
        
        ey = np.squeeze( self.eyring_weights( [A,B] ,x.T) )
        dG = np.squeeze( C*self.dGmax*xA*xB )
        T  = np.squeeze( x.T[0] )

        return ( y - ey ) *T*8.314 - dG 
            

class GrunbergNissan():
    
    def __init__(self,X,y,modelA,modelB):
        self.X = X
        self.y = y
        #self.scaler_ini(X,y)
        self.modelA = modelA
        self.modelB = modelB
        ##self.xscaler = MinMaxScaler()
        ##self.yscaler = MinMaxScaler()
        return
    
    
    def predict(self, x, plot=False):
        wA, wB, A   = self.p
        T,xA = x.T
        xB = 1 - xA
        xx = np.atleast_2d( np.squeeze( x.T[0] ) ).T
        #print(xx.shape)
        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) ) 

        
        amix = A #+ B*T/300 + C*T**2/300**2
        
        if plot:
            plt.plot( xx, etaA, "." )
            plt.show()
            plt.close()        

            #plt.plot(xA,amix)
            #plt.show()
            #plt.close()
        
        ey = xA*(etaA+np.log(wA)) + xB*( etaB+np.log(wB))
        eta  = ey - np.log( xA*wA+xB*wB ) + xA*xB*amix
        #print(eta.shape, self.y.shape)
        eta = np.atleast_2d(eta).T
        #print(eta.shape)
        return eta.T , _
    
    def error(self,p, plot=False):
        self.p = p
        eta, _ = self.predict(self.X, plot=plot)
        #print(eta.shape, self.y.shape)
        err = ( eta-self.y.T )**2 
        #print(err)
        return np.mean( err)

class GrunbergNissanEy():
    
    def __init__(self,X,y,modelA,modelB):
        self.X = X
        self.y = y
        #self.scaler_ini(X,y)
        self.modelA = modelA
        self.modelB = modelB
        ##self.xscaler = MinMaxScaler()
        ##self.yscaler = MinMaxScaler()
        return
    
    
    def predict(self, x, plot=False):
        wA, wB, A   = self.p
        T,xA = x.T
        xB = 1 - xA
        xx = np.atleast_2d( np.squeeze( x.T[0] ) ).T
        #print(xx.shape)
        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) ) 

        
        amix = A/T/8.314*1000 #+ B*T/300 + C*T**2/300**2
        
        if plot:
            plt.plot( xx, etaA, "." )
            plt.show()
            plt.close()        

            #plt.plot(xA,amix)
            #plt.show()
            #plt.close()
        
        ey = xA*(etaA+np.log(wA)) + xB*( etaB+np.log(wB))
        eta  = ey - np.log( xA*wA+xB*wB ) + xA*xB*amix
        #print(eta.shape, self.y.shape)
        eta = np.atleast_2d(eta).T
        #print(eta.shape)
        return eta.T , _
    
    def error(self,p, plot=False):
        self.p = p
        eta, _ = self.predict(self.X, plot=plot)
        #print(eta.shape, self.y.shape)
        err = ( eta-self.y.T )**2 
        #print(err)
        return np.mean( err)
        
class GrunbergNissan4():
    
    def __init__(self,X,y,modelA,modelB):
        self.X = X
        self.y = y
        #self.scaler_ini(X,y)
        self.modelA = modelA
        self.modelB = modelB
        ##self.xscaler = MinMaxScaler()
        ##self.yscaler = MinMaxScaler()
        return
    
    
    def predict(self, x, plot=False):
        A, B, C   = self.p
        T,xA = x.T
        xB = 1 - xA
        xx = np.atleast_2d( np.squeeze( x.T[0] ) ).T
        #print(xx.shape)
        etaA, _ =  np.squeeze( self.modelA.predict(xx) )
        etaB, _ =  np.squeeze( self.modelB.predict(xx) ) 

        
        amix = A + B*T/300 + C*T**2/300**2
        
        if plot:
            plt.plot( xx, etaA, "." )
            plt.show()
            plt.close()        

            #plt.plot(xA,amix)
            #plt.show()
            #plt.close()
        
        eta  = xA*etaA + xB*etaB + xA*xB*amix
        
        return eta, _
    
    def error(self,p, plot=False):
        self.p = p
        eta, _ = self.predict(self.X,plot=plot)
        err = np.mean( ( eta-self.y.T )**2 )
        return err    

class simpleMF():
    """
    Multifidelity Gaussian Process Regression
    
    - use for pure component models
    - ...with several fidelities (experimental AND simulation)
    """    
    def __init__(self,X,y):
        self.X = X
        self.y = y
        
        self.scaler_ini(self.X,y)
        
        X_train = self.scalerX_scale(X)
        y_train = self.scalery_scale(y) #np.atleast_2d( self.yscaler.fit_transform(y) )
        kernel=GPy.kern.Matern32
        kernels = []
        for _ in range(2):
            kernels.append( kernel(1) )
        lin_mf_kernel = emukit.multi_fidelity.kernels.LinearMultiFidelityKernel(kernels)
        gpy_lin_mf_model = GPyLinearMultiFidelityModel(X_train, y_train, lin_mf_kernel, 
                                                       n_fidelities=2)       
        self.model = GPyMultiOutputWrapper(gpy_lin_mf_model, 2, n_optimization_restarts=5)        
        
        return
    
    def train(self):  
        self.model.optimize()
        return
        
    def predict(self,X):
        X_scaled = self.scalerX_scale(X)
        a, b = self.model.predict(X_scaled)
        return self.scalery_uscale(a), self.scalery_uscale(b)-self.ymin
        
    def scaler_ini(self,X,y):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin
    
    def scalery_scale(self,y):
        y = y - self.ymin
        return y/ np.abs( self.ymax - self.ymin )
    
    def scalery_uscale(self,y):
        y = y*np.abs( self.ymax - self.ymin )
        return y + self.ymin   
    

class simpleGP():
    """
    Simple Gaussian Process Regression
    
    - use for pure component models
    - ...with one fidelity (experimental OR simulation)
    """
    def __init__(self,X,y):
        self.X = X
        self.y = y
        
        self.scaler_ini(self.X,y)
        
        X_train = self.scalerX_scale(X)
        y_train = self.scalery_scale(y) #np.atleast_2d( self.yscaler.fit_transform(y) )
        print( X_train.shape, y_train.shape )
        n_restarts = 6

        model_gpy = GPy.models.GPRegression(X_train, y_train )
        model_gpy.n_restarts = n_restarts
        self.model = GPyModelWrapper(model_gpy,n_restarts=n_restarts)        
        self.model.model.Gaussian_noise.fix(0.001)
        #self.model.optimize(verbose=True)        

        return
    
    def train(self):  
        self.model.optimize(verbose=True)
        return
        
    def predict(self,X):
        X_scaled = self.scalerX_scale(X)
        a, b = self.model.predict(X_scaled)
        return self.scalery_uscale(a), self.scalery_uscale(b)-self.ymin
        
    def scaler_ini(self,X,y):
        self.Xmin = np.min(X,axis=0)
        self.Xmax = np.max(X,axis=0)
        self.ymin = np.min(y)
        self.ymax = np.max(y)
        return
    
    def scalerX_scale(self,X):
        X = X - self.Xmin
        return X/ np.abs( self.Xmax - self.Xmin )
    
    def scalerX_uscale(self,X):
        X = X*np.abs( self.Xmax - self.Xmin )
        return X + self.Xmin
    
    def scalery_scale(self,y):
        y = y - self.ymin
        return y/ np.abs( self.ymax - self.ymin )
    
    def scalery_uscale(self,y):
        y = y*np.abs( self.ymax - self.ymin )
        return y + self.ymin 

"""
############################################


############################################

MAXS PARTLY OUTDATED PLOTTING FUNS

############################################


############################################
"""

    
def plot_modelMF(modelMF,X_data,y_data,X_data_test,y_data_test,
         X_data_val=[],y_data_val=[],save=True,savepath=""):
   
    msize=8 
    mwidth = 2
    fsize=16
    alpha=0.7
    lsize = 2    
    framewidth = 3

    ylim = [ np.min( [np.min(y_data),np.min(y_data_test)] )-1.25, np.max( [np.max(y_data),np.max(y_data_test)] )+0.25 ]
    #ylim = [ round(x,0) for x in ylim ]
    xlim = [-0.05,1.05]
    
    a,b = modelMF.predict(X_data)
    a_test,b_test = modelMF.predict(X_data_test)

    a = np.squeeze(a)
    a_test = np.squeeze(a_test)
    y_data = np.squeeze(y_data)
    y_data_test = np.squeeze(y_data_test)

    a_exp = np.exp(a)
    y_data_exp = np.exp(y_data)
    a_test_exp = np.exp(a_test)
    y_data_test_exp = np.exp(y_data_test)

    p0 =  X_data[:,-1]==0 
    p1 =  X_data[:,-1]==1 

    pred_error = np.mean( np.abs(a_test - y_data_test )/ np.abs(y_data_test) )*100
    pred_error_exp = np.mean( np.abs( a_test_exp - y_data_test_exp )/ np.abs(y_data_test_exp) )*100


    ####################

    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)    
    plt.plot( X_data[:,1], y_data, "x", color="black", linestyle="None", label="training data",
             #marker= "o", markersize=8, alpha= 0.5, )
             markersize=msize, markeredgewidth=mwidth )
    #plt.plot( X_data_test[:,1], y_data_test, "x", color="grey", 
    #         label="test data",markersize=msize, markeredgewidth=mwidth )
    plt.plot( X_data[:,1][p0], a[p0], "o", color="cornflowerblue", 
             label="model (simulation)",markersize=msize,  alpha= alpha )
    plt.plot( X_data[:,1][p1], a[p1], "o", color="magenta", 
             label="model (experimental)",markersize=msize,  alpha= alpha )
    #plt.plot( X_data_test[:,1], a_test, ".g",markersize=msize , 
    #         label="test prediction "+str(round(pred_error_exp,1))+"%" )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False,loc="lower left")    
    if save:
        plt.savefig(savepath+"eyringMF_log_train.png",bbox_inches='tight')
        plt.savefig(savepath+"eyringMF_log_train.pdf",bbox_inches='tight')
    plt.show()
    plt.close()

    ########
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)     
    #plt.plot( X_data[:,1], y_data, "kx", label="training data",markersize=msize, markeredgewidth=mwidth )
    plt.plot( X_data_test[:,1], y_data_test, "x", color="black", linestyle="",
             label="experimental",markersize=msize, markeredgewidth=mwidth )
    #plt.plot( X_data[:,1][p0], a[p0], ".", color="cornflowerblue", 
    #         label="simulation (pred)",markersize=msize )
    #plt.plot( X_data[:,1][p1], a[p1], ".", color="magenta", 
    #         label="experimental (pred)",markersize=msize )
    plt.plot( X_data_test[:,1], a_test,  "o", color="magenta",
             markersize=msize , alpha=alpha,
             label="model prediction "+str(round(pred_error_exp,1))+"%" )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False,loc="lower left")    
    if save:
        plt.savefig(savepath+"eyringMF_log_pred.png",bbox_inches='tight')
        plt.savefig(savepath+"eyringMF_log_pred.pdf",bbox_inches='tight')
    plt.show()
    plt.close()    
    

    if np.sum( np.array(y_data_val).shape) > 0:
        a_val,b_val = modelMF.predict(X_data_val)

        a_val = np.squeeze(a_val)
        y_data_val = np.squeeze(y_data_val)

        a_val_exp = np.exp(a_val)
        y_data_val_exp = np.exp(y_data_val)

        p0v =  X_data_val[:,-1]==0 
        p1v =  X_data_val[:,-1]==1 

        pred_error = np.mean( np.abs(a_val - y_data_val )/ np.abs(y_data_val) )*100
        pred_error_exp = np.mean( np.abs( a_val_exp - y_data_val_exp )/ np.abs(y_data_val_exp) )*100
        print(  )

        ####################

        fig, ax = plt.subplots()
        for location in ['left', 'right', 'top', 'bottom']:
            ax.spines[location].set_linewidth(framewidth)    
        plt.plot( X_data_val[:,1], y_data_val, "x", color="black", linestyle="None", label="validation data",
                 #marker= "o", markersize=8, alpha= 0.5, )
                 markersize=msize, markeredgewidth=mwidth )
        plt.plot( X_data_val[:,1][p0v], a_val[p0v], "o", color="cornflowerblue", 
                 label="model (simulation)",markersize=msize,  alpha= alpha )
        plt.plot( X_data_val[:,1][p1v], a_val[p1v], "o", color="magenta", 
                 label="model (experimental)",markersize=msize,  alpha= alpha )

        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
        plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
        plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
        plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
        plt.yticks(fontsize=fsize)  
        plt.legend(fontsize=fsize,frameon=False,loc="lower left")    
        if save:
            plt.savefig(savepath+"eyringMF_log_val.png",bbox_inches='tight')
            plt.savefig(savepath+"eyringMF_log_val.pdf",bbox_inches='tight')
        plt.show()
        plt.close()        
    
    #plt.plot( X_data[:,1], y_data_exp, "kx", label="training data",markersize=msize, markeredgewidth=mwidth )
    #plt.plot( X_data_test[:,1], y_data_test_exp, "x", color="grey", 
    #         label="test data",markersize=msize, markeredgewidth=mwidth )
    #plt.plot( X_data[:,1][p0], a_exp[p0], ".", color="cornflowerblue", 
    #         label="simulation (pred)",markersize=msize )
    #plt.plot( X_data[:,1][p1], a_exp[p1], ".", color="magenta", 
    #         label="experimental (pred)",markersize=msize )
    #plt.plot( X_data_test[:,1], a_test_exp, ".g",markersize=msize , 
    #         label="test prediction "+str(round(pred_error_exp,1))+"%" )
    #plt.xlabel(r"x$_{water}$",fontsize=fsize)
    #plt.ylabel(r"$\eta$  / mPas",fontsize=fsize)
    #plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    #plt.xticks(fontsize=fsize)  
    #plt.yticks(fontsize=fsize)  
    #plt.legend(fontsize=fsize,frameon=False,loc="upper right")
    #if save:
    #    plt.savefig(savepath+"eyringMF_eta.png",bbox_inches='tight')
    #    plt.savefig(savepath+"eyringMF_eta.pdf",bbox_inches='tight')
    #plt.show()
    #plt.close()
    
    a_sub,b_sub = modelMF.predict_subspace(X_data)
    a_sub_test,b_sub_test = modelMF.predict_subspace(X_data_test)

    a_sub = np.squeeze(a_sub)
    a_sub_test = np.squeeze(a_sub_test)
    y_data = np.squeeze(y_data)
    y_data_test = np.squeeze(y_data_test)

    var_train = round(np.mean( np.sqrt(b_sub) ),1)
    var_test  = round(np.mean(np.sqrt(b_sub_test)),1)

    ylim = [ np.min( [np.min(a_sub),np.min(a_sub_test)] )-200, np.max( [np.max(a_sub),np.max(a_sub_test)] )+500 ]    
    ylim = [ y/1000 for y in ylim ]
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)     
    
    plt.plot( X_data[:,1][p0], a_sub[p0]/1000, "o", color="cornflowerblue", 
             label="model (simulation)",markersize=msize,  alpha= alpha )
    plt.plot( X_data[:,1][p1], a_sub[p1]/1000, "o", color="magenta", 
             label="model (experimental)",markersize=msize,  alpha=alpha)
    #plt.plot( X_data_test[:,1], a_sub_test/1000, ".g",markersize=msize, label="experimental test" )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"$\mathrm{\Delta}$G / kJ mol$^{-1}$",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)   
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False,loc="lower center")
    plt.text(.01, .98, r'log likelihood: '+str( round(modelMF.model.gpy_model.log_likelihood(),2) ), 
             ha='left', va='top', transform=plt.gca().transAxes,fontsize=fsize)
    #plt.text(.01, .98, r'mean variance / ( kJ / mol )', ha='left', va='top', 
    #         transform=plt.gca().transAxes,fontsize=fsize)
    plt.text(.01, .92, r'mean std:', ha='left', va='top', 
             transform=plt.gca().transAxes,fontsize=fsize)
    plt.text(.03, .86, r' '+str( var_train )+" J/mol", ha='left', va='top', 
             transform=plt.gca().transAxes,fontsize=fsize)
    #plt.text(.03, .80, r'test  '+str( var_test )+" J/mol", ha='left', va='top', 
    #         transform=plt.gca().transAxes,fontsize=fsize)
    if save:
        plt.savefig(savepath+"eyringMF_sub_train.png",bbox_inches='tight')
        plt.savefig(savepath+"eyringMF_sub_train.pdf",bbox_inches='tight')    
    plt.show()
    plt.close()      
    
    ############################
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)     
    
    #plt.plot( X_data[:,1][p0], a_sub[p0]/1000, ".",markersize=msize, color="cornflowerblue", 
    #         label="simulation train" )
    #plt.plot( X_data[:,1][p1], a_sub[p1]/1000, ".",markersize=msize, color="magenta", 
    #         label="experimental train" )
    plt.plot( X_data_test[:,1], a_sub_test/1000,  "o", color="magenta",
             markersize=msize , alpha=alpha,
              label="model prediction" )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"$\mathrm{\Delta}$G / kJ mol$^{-1}$",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False,loc="lower center")
    #plt.text(.01, .98, r'log likelihood: '+str( round(modelMF.model.gpy_model.log_likelihood(),2) ), 
    #         ha='left', va='top', transform=plt.gca().transAxes,fontsize=fsize)
    #plt.text(.01, .98, r'mean variance / ( kJ / mol )', ha='left', va='top', 
    #         transform=plt.gca().transAxes,fontsize=fsize)
    plt.text(.01, .98, r'mean std:', ha='left', va='top', 
    #         transform=plt.gca().transAxes,fontsize=fsize)
    #plt.text(.03, .86, r'train '+str( var_train )+" J/mol", ha='left', va='top', 
             transform=plt.gca().transAxes,fontsize=fsize)
    #plt.text(.03, .80, r'test  '+str( var_test )+" J/mol", ha='left', va='top', 
    #         transform=plt.gca().transAxes,fontsize=fsize)
    plt.text(.03, .92, r' '+str( var_test )+" J/mol", ha='left', va='top', 
             transform=plt.gca().transAxes,fontsize=fsize)    
    if save:
        plt.savefig(savepath+"eyringMF_sub_pred.png",bbox_inches='tight')
        plt.savefig(savepath+"eyringMF_sub_pred.pdf",bbox_inches='tight')    
    plt.show()
    plt.close()      
    
    ############################
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)     
    
    #plt.plot( X_data[:,1][p0], a_sub[p0]/1000, ".",markersize=msize, color="cornflowerblue", 
    #         label="simulation train" )
    #plt.plot( X_data[:,1][p1], a_sub[p1]/1000, ".",markersize=msize, color="magenta", 
    #         label="experimental train" )
    sc = plt.scatter( X_data_test[:,1], a_sub_test/1000, c=X_data_test[:,0],  marker="o",
             s=80 , alpha=alpha, label="model prediction" )
    cbar = plt.colorbar(sc)
    cbar.set_label(r"T / K",fontsize=fsize, rotation=-270)
    cbar.ax.tick_params(labelsize=fsize)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"$\mathrm{\Delta}$G / kJ mol$^{-1}$",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    #plt.legend(fontsize=fsize,frameon=False,loc="lower center")
    if save:
        plt.savefig(savepath+"eyringMF_sub_train_temp.png",bbox_inches='tight')
        plt.savefig(savepath+"eyringMF_sub_train_temp.pdf",bbox_inches='tight')    
    plt.show()    
    plt.close()
    
    if np.sum(np.array(y_data_val).shape) > 0:    
        a_sub_val,b_sub_val = modelMF.predict_subspace(X_data_val)

        a_sub_val = np.squeeze(a_sub_val)
        y_data_val = np.squeeze(y_data_val)

        var_val  = round(np.mean(np.sqrt(b_sub_val)),1)

        fig, ax = plt.subplots()
        for location in ['left', 'right', 'top', 'bottom']:
            ax.spines[location].set_linewidth(framewidth)     

        plt.plot( X_data_val[:,1][p0v], a_sub_val[p0v]/1000, "o", color="cornflowerblue", 
                 label="model (simulation)",markersize=msize,  alpha= alpha )
        plt.plot( X_data_val[:,1][p1v], a_sub_val[p1v]/1000, "o", color="magenta", 
                 label="model (experimental)",markersize=msize,  alpha=alpha)
        #plt.plot( X_data_val[:,1], a_sub_val/1000, ".g",markersize=msize, label="experimental val" )
        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
        plt.ylabel(r"$\mathrm{\Delta}$G / kJ mol$^{-1}$",fontsize=fsize)
        plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
        plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)   
        plt.yticks(fontsize=fsize)  
        plt.legend(fontsize=fsize,frameon=False,loc="lower center")
        plt.text(.01, .98, r'log likelihood: '+str( round(modelMF.model.gpy_model.log_likelihood(),2) ), 
                 ha='left', va='top', transform=plt.gca().transAxes,fontsize=fsize)
        #plt.text(.01, .98, r'mean variance / ( kJ / mol )', ha='left', va='top', 
        #         transform=plt.gca().transAxes,fontsize=fsize)
        plt.text(.01, .92, r'mean std:', ha='left', va='top', 
                 transform=plt.gca().transAxes,fontsize=fsize)
        plt.text(.03, .86, r' '+str( var_train )+" J/mol", ha='left', va='top', 
                 transform=plt.gca().transAxes,fontsize=fsize)
        #plt.text(.03, .80, r'val  '+str( var_val )+" J/mol", ha='left', va='top', 
        #         transform=plt.gca().transAxes,fontsize=fsize)
        if save:
            plt.savefig(savepath+"eyringMF_sub_val.png",bbox_inches='tight')
            plt.savefig(savepath+"eyringMF_sub_val.pdf",bbox_inches='tight')    
        plt.show()
        plt.close() 
    
    return    


def plot_modelGN(modelGN,X_data,y_data,save=True,savepath="",what=""):
   
    msize=8 
    mwidth = 2
    fsize=16
    alpha=0.7
    lsize = 2    
    framewidth = 3

    ylim = [ np.min( y_data )-1.25, np.max( y_data )+0.25 ]
    #ylim = [ round(x,0) for x in ylim ]
    xlim = [-0.05,1.05]
    
    a,b = modelGN.predict(X_data)

    a = np.squeeze(a)
    y_data = np.squeeze(y_data)

    a_exp = np.exp(a)
    y_data_exp = np.exp(y_data)

    pred_error_exp = np.mean( np.abs( a_exp - y_data_exp )/ np.abs(y_data_exp) )*100


    ####################

    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)    
    plt.plot( X_data[:,1], y_data, "x", color="black", linestyle="None", label=what+"data",
             #marker= "o", markersize=8, alpha= 0.5, )
             markersize=msize, markeredgewidth=mwidth )
    plt.plot( X_data[:,1], a, "o", color="magenta", 
             label="model "+str(round(pred_error_exp,1))+"%",markersize=msize,  alpha= alpha )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"x$_\mathrm{water}$",fontsize=fsize)
    plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks( [0,0.25,0.5,0.75,1] ,fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False,loc="lower left")    
    if save:
        plt.savefig(savepath+"modelGN_log.png",bbox_inches='tight')
        plt.savefig(savepath+"modelGN_log.pdf",bbox_inches='tight')
    plt.show()
    plt.close()    
    


def plot_modelMFPure(model,X_data,y_data,save=True,savepath="",gp_model=False,gp_model_model="",gp_model_name="GP model"):
   
    msize=8 
    mwidth = 2
    fsize=16
    alpha=0.7
    lsize = 2    
    framewidth = 3
    
    p0 = X_data.T[1] == 0
    p1 = X_data.T[1] == 1    
    
    pred,b = model.predict(X_data)

    ylim = [ np.min( y_data )-0.25, np.max( y_data )+0.25 ]
    xlim = [ np.min( X_data.T[0] )-20, np.max( X_data.T[0] )+20 ]    
    
    tee = np.concatenate( [np.linspace(xlim[0],xlim[1],100),np.linspace(xlim[0],xlim[1],100)] )
    fid = np.concatenate( [np.zeros(100) , np.ones(100) ] )
    X_tst = np.array( [ tee,fid  ] ).T
    pred_tst,b = model.predict(X_tst)
    
    ylim = [ np.min( pred_tst )-0.25, np.max( pred_tst )+0.25 ]
    
    if gp_model:
        X_gp = np.atleast_2d( np.linspace(xlim[0],xlim[1],100) ).T
        pred_tst_gp,b = gp_model_model.predict(X_gp)   
        ylim = [ np.min( pred_tst )-0.25, np.max( pred_tst )+0.5 ]
    
    xlim = [ np.min( X_tst.T[0] )-5, np.max( X_tst.T[0] )+5 ]         
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)        

    if gp_model:
        plt.plot(X_gp.T[0], pred_tst_gp, "-", color="blue", label=gp_model_name ,linewidth=lsize,  alpha=alpha)
    
    plt.plot( X_data.T[0], y_data,"x", color="black", linestyle="None", label="training data",
             #marker= "o", markersize=8, alpha= 0.5, )
             markersize=msize, markeredgewidth=mwidth )
    plt.plot( X_tst.T[0][:100], pred_tst[:100], "-", color="cornflowerblue", linewidth=lsize,  alpha= alpha )
    plt.plot( X_tst.T[0][100:], pred_tst[100:], "-", color="magenta", linewidth=lsize,  alpha= alpha )
    plt.plot( X_data.T[0][p0], pred[p0], "o", color="cornflowerblue", 
             label="model (simulation)",markersize=msize,  alpha= alpha )
    plt.plot( X_data.T[0][p1], pred[p1], "o", color="magenta", 
             label="model (experimental)",markersize=msize,  alpha= alpha )
    plt.xlim(xlim)
    plt.ylim(ylim)    
    plt.xlabel("T \ K",fontsize=fsize)
    plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks(fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False)
    if save:
        plt.savefig(savepath+"MF_pure.png",bbox_inches='tight')
        plt.savefig(savepath+"MF_pure.pdf",bbox_inches='tight')
    plt.show()
    plt.close()      

        
def plot_modelGPPure(model,X_data,y_data,save=True,savepath="",T_minmax=np.array([])):
   
    msize=8 
    mwidth = 2
    fsize=16
    alpha=0.7
    lsize = 2    
    framewidth = 3
    
    pred,b = model.predict(X_data)
    
    if np.sum( np.array(T_minmax).shape ) > 0:
        ylim = [ np.min( y_data )-0.25, np.max( y_data )+0.25 ]
        xlim = [ np.min( X_data.T[0] )-20, np.max( X_data.T[0] )+20 ]           
        X_tst = np.atleast_2d( np.linspace( np.min(T_minmax), np.max(T_minmax),100) ).T
    else:
        ylim = [ np.min( y_data )-0.25, np.max( y_data )+0.25 ]
        xlim = [ np.min( X_data.T[0] )-20, np.max( X_data.T[0] )+20 ]           
        X_tst = np.atleast_2d( np.linspace(xlim[0],xlim[1],100) ).T
    pred_tst,b = model.predict(X_tst)

    ylim = [ np.min( pred_tst )-0.25, np.max( pred_tst )+0.25 ]
    xlim = [ np.min( X_tst.T[0] )-5, np.max( X_tst.T[0] )+5 ]    
    
    fig, ax = plt.subplots()
    for location in ['left', 'right', 'top', 'bottom']:
        ax.spines[location].set_linewidth(framewidth)        

    plt.plot( X_data.T[0], y_data,"x", color="black", linestyle="None", label="training data",
             #marker= "o", markersize=8, alpha= 0.5, )
             markersize=msize, markeredgewidth=mwidth )
    plt.plot( X_tst.T[0], pred_tst, "-", color="magenta", linewidth=lsize,  alpha= alpha )
    plt.plot( X_data.T[0], pred, "o", color="magenta", 
             label="model",markersize=msize,  alpha= alpha )
    plt.xlim(xlim)
    plt.ylim(ylim)    
    plt.xlabel("T \ K",fontsize=fsize)
    plt.ylabel(r"ln ($\mathrm{\eta}$ / mPa.s)",fontsize=fsize)
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(5))
    plt.xticks(fontsize=fsize)  
    plt.yticks(fontsize=fsize)  
    plt.legend(fontsize=fsize,frameon=False)
    if save:
        plt.savefig(savepath+"GP_pure.png",bbox_inches='tight')
        plt.savefig(savepath+"GP_pure.pdf",bbox_inches='tight')
    plt.show()
    plt.close()      