import numpy as np

class TwoStageIDTModel:
    """Two-stage Ignition Delay Time Model
    
    This class implements the two-stage ignition delay time model with
    protection against numerical instabilities.
    """
    def __init__(self, params):
        # Set model parameters from parameter list
        # Parameter order: A1, b1, c1, n1, E1, Ah, bh, ch, nh, Eh, Teq, k, w, u, s, C0, xf
        self.A1, self.b1, self.c1, self.n1, self.E1, self.Ah, self.bh, self.ch, self.nh, self.Eh, \
        self.Teq, self.k, self.w, self.u, self.s, self.C0, self.xf = params
    
    def calculate_idt_1st(self, p, T, phi, f_molar):
        """Calculate first-stage IDT"""
        temp_1st = self.A1 * phi ** self.b1 * f_molar** self.c1 * p ** self.n1 * np.exp(self.E1 / T)
        temp_1st = np.nan_to_num(temp_1st, nan=1e40,posinf=1e40, neginf=1e-30)
        return np.clip(temp_1st, 1e-30, 1e40)
    
    def calculate_idt_hi(self, p, T, phi, f_molar):
        """Calculate high-temperature IDT with overflow protection"""
        temp_hi = self.Ah * phi ** self.bh * f_molar** self.ch * p ** self.nh * np.exp(self.Eh / T)
        temp_hi = np.nan_to_num(temp_hi, nan=1e40, posinf=1e40, neginf=1e-30)
        return np.clip(temp_hi, 1e-30, 1e40)
    
    def calculate_delta_Tcf(self, p, T, phi, f_molar, smooth=False):
        """First-stage cold-flame temperature rise (K), physical temperature rise by default (no C0 smoothing).
        smooth=False: physical temperature rise (C0=0 limit, i.e. max(delta,0)), used for temperature-rise pre-fit and audit;
        smooth=True:  smoothed version with C0, used only for constructing the IDT cross-term.
        """
        # Use local variables to avoid mutating instance state (self.k is a model parameter and must not be polluted by clip)
        k = np.clip(self.k, -10, 10)
        product = p ** k * phi ** self.u * f_molar ** self.s
        D_Tcf = np.clip(self.w * (T - self.Teq * product), -1e5, 1e5)
        if not smooth:
            return np.maximum(D_Tcf, 0.0)
        return 0.5 * (D_Tcf + np.sqrt(np.maximum(D_Tcf ** 2 + self.C0, 1e-10)))

    def calculate_idt_cf(self, p, T, phi, f_molar):
        """Calculate cross-term IDT"""
        Tcf = T + self.calculate_delta_Tcf(p, T, phi, f_molar, smooth=True)
        pcf = Tcf / T * p
        Ti = self.xf * (Tcf - T) + T
        temp_cf = self.Ah * phi ** self.bh * f_molar** self.ch * pcf ** self.nh * np.exp(self.Eh / Ti)
        temp_cf = np.nan_to_num(temp_cf, nan=1e40, posinf=1e40, neginf=1e-30)
        return np.clip(temp_cf, 1e-30, 1e40)
    
    def calculate_pcf(self, p, T, phi, f_molar):
        """Calculate cool-flame pressure"""
        Tcf = T + self.calculate_delta_Tcf(p, T, phi, f_molar)
        pcf = Tcf / T * p
        return pcf

    def calculate_idt(self, p, T, phi, f_molar):
        """Calculate total IDT with protection against negative values"""
        t1 = self.calculate_idt_1st(p, T, phi, f_molar)
        t_hi = self.calculate_idt_hi(p, T, phi, f_molar)
        t_cf = self.calculate_idt_cf(p, T, phi, f_molar)
        
        total_idt = t1 + t_cf * (1 - t1/t_hi)
        total_idt = np.nan_to_num(total_idt, nan=1e40, posinf=1e40, neginf=1e-30)      
        return np.clip(total_idt, 1e-30, 1e40)
