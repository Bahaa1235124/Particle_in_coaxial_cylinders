from scipy.special import jn, yn, iv, kv, jn_zeros, jnp_zeros
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

def calculation_for_energy(k=np.linspace(0,100,10000), max_roots=1000, a=1, b_values = np.linspace(1.1,30,100), L_values = np.linspace(1,10,50),
                            m_values = np.array([0,1,2,3,4,5]), n_max = 20, tolerance=1e-6):

    def f1(m, a, b, k):
        return jn(m,k*a) * yn(m,k*b) - jn(m,k*b) * yn(m,k*a)

    def remove_similar_values(lst, tolerance=1e-6):
        result = []
        for num in sorted(lst):
            if not result or abs(num - result[-1]) > tolerance:
                result.append(num)
        return np.array(result)

    # find the roots { k=sqrt(l^2+E) } for each m value (and a,b)
    def finding_roots(m,a,b, tolerance=1e-6):
        tol=1e-16
        max_iter=1000
        y = f1(m=m, a=a, b=b, k=k)
        k_1 = k[np.where(np.abs(y) <= 0.0001)[0]]
        k_0 = k_1 + 0.0001e9
        

        converged = np.zeros_like(k_1, dtype=bool)
        iterations = np.zeros_like(k_1, dtype=int)
        
        for i in range(max_iter):
            # Only process elements that haven't converged yet
            mask = ~converged
            
            if not np.any(mask):
                break  # All have converged
            
            # Compute function values
            f_k1 = f1(m, a, b, k_1[mask])
            f_k0 = f1(m, a, b, k_0[mask])
            
            # Secant update
            denominator = f_k1 - f_k0
            # Avoid division by zero (you might want to handle this differently)
            valid = np.abs(denominator) > 1e-10
            k_new = k_1[mask].copy()
            
            k_new[valid] = k_1[mask][valid] - f_k1[valid] * (k_1[mask][valid] - k_0[mask][valid]) / denominator[valid]
            
            # Check for convergence
            diff = np.abs(k_new - k_1[mask])
            newly_converged = diff < tol
            
            # Update arrays
            k_0[mask] = k_1[mask]
            k_1[mask] = k_new
            iterations[mask] += 1
            converged[mask] = newly_converged

        return remove_similar_values(lst=k_1, tolerance=tolerance)

    # get several roots for  { k=sqrt(l^2+E) } from several {b} values 
    def get_all_roots(m,a,b_values, tolerance=1e-6):
        num_roots = []
        K = np.full((len(b_values), max_roots), np.nan)
        for i, b in enumerate(b_values):
            roots = finding_roots(m=m, a=a, b=b, tolerance=tolerance)
            num_roots.append(len(roots))
            if len(roots) > 0:
                K[i, :len(roots)] = roots 
        

        K = K.T[0:min(num_roots)]

        return K

    def compute_E_5D(m_values, a, b_values, L_values, n_max=20, tolerance=1e-6):
        # First pass: Find max number of roots across all (m, b)
        max_roots = 0
        for m in m_values:
            K_m = get_all_roots(m=m, a=a, b_values=b_values, tolerance=tolerance)  # Shape: (n_k, n_b)
            max_roots = max(max_roots, K_m.shape[0])  # Use n_k (first dim)
        
        # Initialize padded K_all
        n_m = len(m_values)
        n_b = len(b_values)
        K_all = np.full((n_m, max_roots, n_b), np.nan)
        
        # Fill K_all
        for m_idx, m in enumerate(m_values):
            K_m = get_all_roots(m=m, a=a, b_values=b_values)  # Shape: (n_k, n_b)
            n_k = K_m.shape[0]
            K_all[m_idx, :n_k, :] = K_m  # Fill all b values at once
        
        # Compute l = nπ/L (shape: n_L × n_l)
        n = np.arange(1, n_max+1)
        l_all = n[np.newaxis, :] * np.pi / L_values[:, np.newaxis]  # Shape: (n_L, n_l)
        
        # Reshape for broadcasting
        # K_all: (n_m, n_k, n_b, 1, 1)
        # l_all: (1, 1, 1, n_l, n_L)
        E_5D = K_all[..., np.newaxis, np.newaxis]**2 - l_all**2  # Shape: (n_m, n_k, n_b, n_l, n_L)
        
        return E_5D

    
    E = compute_E_5D(m_values=m_values, a=a, b_values=b_values, L_values=L_values, n_max=n_max, tolerance=tolerance)
    return E # shape (m, k, b, L, l::n)


#constants
me = 9.10938356e-31 # electron mass
hbar = 1.054571800e-34 # reduced planck constant
ev = 1.602176634e-19

max_roots=3000
a=1e-9

b_values = np.linspace(1.1,30,100)*1e-9
L_values = np.linspace(1,10,100)*1e-9
m_values = np.array([0,1,2,3])
n_max = 4
k = np.linspace(0.2,100,10000)*1e9
tolerance = 1e-6

# shape (m, k, b, L, l::n)
E = hbar**2/(2*me*ev) * calculation_for_energy(k=k, max_roots=max_roots, a=a, b_values=b_values, L_values=L_values, m_values=m_values, n_max=n_max, tolerance=tolerance)
def plotting(L_values, b_values):

    def plot_variable_L(b, starting=0):
        plt.figure()
        e_max=0
        for n in range(0,n_max):
            for m in m_values:
                for e in E[m,:,b,:,n]:
                    e_max = max(np.nanmax(e[starting:][starting:]), e_max) if not np.isnan(np.nanmax(e[starting:][starting:])) else e_max
                    plt.plot(L_values*1e9, e, color='blue', linewidth=0.16)
                    del e

        plt.xlabel('Length of the tube (nm)', fontweight='bold')
        plt.ylabel('Energy eigenvalues (eV)', fontweight='bold')
        plt.title(f'b={b_values[b]*1e9:2.3f} nm', fontweight='bold', fontsize=14)
        plt.ylim(0,e_max)
        #plt.show()
        plt.savefig(f'../figures/Energy/b/b={b_values[b]*1e9:2.3f}.png')
        plt.close()

    def plot_variable_b(L, starting=0):
        plt.figure()
        e_max=0
        for n in range(0,n_max):
            for m in m_values:
                for e in E[m,:,:,L,n]:
                    #e_max=max(np.nanmax(e[starting:][starting:]), e_max)
                    e_max = max(np.nanmax(e[starting:][starting:]), e_max) if not np.isnan(np.nanmax(e[starting:][starting:])) else e_max
                    plt.plot(b_values[starting:]*1e9, e[starting:], color='blue', linewidth=0.06)
                    del e

        plt.xlabel('outer radius of the tube (nm)', fontweight='bold')
        plt.ylabel('Energy eigenvalues (eV)', fontweight='bold')
        plt.title(f'L={L_values[L]*1e9:2.3f} nm', fontweight='bold', fontsize=14)
        plt.ylim(0,e_max/3)
        #plt.show()
        plt.savefig(f'../figures/Energy/L/L={L_values[L]*1e9:2.3f}.png')
        plt.close()

    for L in np.linspace(0, len(L_values) - 1, 10, dtype=int):
        plot_variable_b(L=L, starting=10)

    for b in np.linspace(0, len(b_values) - 1, 10, dtype=int):
        plot_variable_L(b=b)
    


#plotting(L_values=L_values, b_values=b_values)


def wavefunction(a,b_values, L_values):

    def Radial_function(m, a, b:int, L:int, n, k:int):
        n=n
        while E[m,k,b,L,n] < 0:
            n=np.mod(n+1, n_max)
        l=(n+1)*np.pi/L_values[L]
        r = np.linspace(a,b_values[b],10000)
        e = E[m,k,b,L,n] *(2*me*ev)/hbar**2
        print(f'n={n}----k={np.sqrt(l**2 + e)}, <=> E={e}')
        x=np.sqrt(l**2 + e)*r
        y = jn(m,x) - (jn(m,np.sqrt(l**2 + e)*a)/yn(m,np.sqrt(l**2 + e)*a))*yn(m,x)
        y=y**2
        norm=sum(y)*(r[1]-r[0])
        y=y/norm
        return n, r*1e9, y, E[m,k,b,L,n]

    b_index = 0
    L_index = 0

    n_1, x_1,y_1, e_1 = Radial_function(m=0, a=a, b=b_index, L=L_index, n=0, k=0)
    n_2, x_2,y_2, e_2 = Radial_function(m=0, a=a, b=b_index, L=L_index, n=0, k=10)
    n_3, x_3,y_3, e_3 = Radial_function(m=0, a=a, b=b_index, L=L_index, n=0, k=25)
    print(f'n={n_1}, n={n_2}')
    plt.plot(x_1,y_1, label=f'E={e_1:2.3f} eV')
    plt.plot(x_2,y_2+1.1*max(y_1), label=f'E={e_2:2.3f} eV')
    plt.plot(x_3,y_3+2.2*max(y_2), label=f'E={e_3:2.3f} eV')
    plt.legend()

    plt.axvline(x=a*1e9, color='k').set_dashes([2, 2])
    plt.axvline(x=b_values[b_index]*1e9, color='k').set_dashes([2, 2])

    plt.title(f'b={b_values[b_index]*1e9:2.3f} nm, L={L_values[L_index]*1e9:2.3f} nm', fontweight='bold', fontsize=14)
    plt.xlabel(f'r (nm)', fontweight='bold')
    plt.ylabel(r'$\mathbf{|R(r)|^2}$', fontweight='bold')
    #plt.savefig(f'../figures/Wavefunction/b={b_values[b_index]*1e9:2.3f}_L={L_values[b_index]*1e9:2.3f}.png')
    plt.show()

#wavefunction(a=a,b_values=b_values,L_values=L_values)
    

