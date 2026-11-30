% Fits the PET data in 'TAC' to an irreversible 2 tissue compartment model.
%
%
% INPUTS
%   plasmaTime      = tx1 array of blood/plasma timepoints      [s]
%   plasmaActivity  = tx1 array of plasma tracer concentration  [kBq]
%   bloodActivity   = tx1 array of blood tracer concentration   [kBq]
%   TAC             = Fx1 array of ROI concentration            [kBq]
%   midTimes        = Fx1 array of TAC mid-frame times          [s]
%   ROInames        = Nx1 array of ROI names to be estimated
%   i               = Iteration number used to pair ROI name with
%                     output data.
%
% OUTPUTS
%   OutData         = Struct containing ROI name, K1, k2, k3, k_i,
%                     MSE, and Cov of K1-3
%   fitTAC          = FxR struct containing fitted TACs for plotting
%   R               = FxR struct containing residual error of TACs
%   Cp              = Interpolated plasma signal
%   Cb              = Interpolated whole blood signal
%
% created by Emilie H. Kuszon and Markus Rex, 2026-06-24. 
% Parts of the code are inspired by GLL and CS.


function [OutData, fitTAC, R, Cp, Cb] = estm_2TCM_irr(plasmaTime,plasmaActivity,bloodActivity,TAC,midTimes,ROInames,i)

%MODEL PARAMETERS
startParam = [0.05 0.05 0.05]; %start parameters

midTimes_min = midTimes/60; % midtime vector, [min]
time_plasma_min = plasmaTime/60; % plasma and wholeblood time vector, [min] 


%INTERPOLATION OF PLASMA AND WHOLEBLOOD (inspired by GLL)
stepSize = 1/30; % needed when blood is not sampled at equal intervals

plasmaTime = time_plasma_min(1):stepSize:time_plasma_min(end); 
Cp = interp1(time_plasma_min,plasmaActivity,plasmaTime,'pchip'); 
Cb = interp1(time_plasma_min,bloodActivity,plasmaTime,'pchip'); 
    
time = plasmaTime(:); % general time vector for fitting, [min]

% FITTING    
modelfunc = @(Ks,X)fit_model(Ks,time,Cp,Cb,X,stepSize); % get model function for fitting

[Ks,R,J,CovB,MSE] = nlinfit(midTimes_min,TAC,modelfunc,startParam); % get parameters and statistics from fit

fitTAC = fit_model(Ks,time,Cp,Cb,midTimes_min,stepSize); % get modelInterp, fitted tacs for plotting

Ks(4) = Ks(1)*Ks(3)/(Ks(2)+Ks(3)); % collecting Ki values from parameters  
    
% COLLECT ALL OUTPUT DATA 
OutData.Region = strrep(ROInames(i),'"','');
OutData.K1 = Ks(1);
OutData.k2 = Ks(2);
OutData.k3 = Ks(3);
OutData.k_i = Ks(1)*Ks(3)/(Ks(2)+Ks(3));
OutData.MSE = MSE;
OutData.Cov_K1 = sqrt(CovB(1,1))/Ks(1); 
OutData.Cov_k2 = sqrt(CovB(2,2))/Ks(2);
OutData.Cov_k3 = sqrt(CovB(3,3))/Ks(3);

function modelInterp = fit_model(Ks,time,Cp,Cb,midTimes, stepSize)
%SUPPORT FUNCTION FOR NLINFIT (has to be included at the end of script)

    % Rate constants, [1/min]
    K1 = Ks(1);
    k2 = Ks(2);
    k3 = Ks(3);
   
    % plasma, whole blood, and time data
    Cp = Cp(:);
    Cb = Cb(:);
    time = time(:);
    vB = 0.05; % blood volume, [in percent] 

    % irreversible 2tcm impulse response function
    irf = K1*k3/(k2+k3) + ...
         (K1*k2/(k2+k3)).*exp(-(k2+k3).*time);
  
    irf = irf(:);

    % convolution 
    tmp = conv(Cp,irf);
    tmp = tmp(1:length(Cp));
    
    % determining modelcuve and making blood volume correction
    modelcurve = (1-vB)*stepSize*tmp + vB*Cb;
    
    % interpolate to pet frame mid times
    modelInterp = interp1(time,modelcurve,midTimes,'pchip','extrap');
    
    modelInterp = modelInterp(:);
     
end
end
