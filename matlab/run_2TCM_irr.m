% Call function for the irreversible 2 tissue compartment model
%
% INPUTS
%   plasmaFile  = .smpl file with col1 = time and col2 = activity [kBq/cc]
%   bloodFile   = .smpl file with col1 = time and col2 = activity [kBq/cc]
%   tacFile     = nonPVE.tac file with ROIs and activity levels   [Bq/cc]
%
% OUTPUTS
%   Data.fitTAC = FxN fitted TACs for each ROI
%   Data.R      = FxN Residual error for each TAC
%   Data.t      = Time vector for TACs and residual in minutes
%   irr_TACdata = .txt file containing:
%                 Region, K1, k2, k3, k_i, MSE, and Cov for K1-3, tab delimited
%
% created by Emilie H. Kuszon and Markus Rex, 2026-06-24. 
% Parts of the code are inspired by GLL and CS.

function Data = run_2TCM_irr(plasmaFile,bloodFile,tacFile)

plasmaData = readmatrix(plasmaFile, 'FileType', 'text');
plasmaData = rmmissing(plasmaData);
plasmaTime = plasmaData(:,1); %[sec]
time_plasma_min = plasmaTime/60;
interpTime = time_plasma_min(1):1/30:time_plasma_min(end);
plasmaActivity = plasmaData(:,2);

bloodData = readmatrix(bloodFile, 'FileType', 'text');
bloodData = rmmissing(bloodData);
bloodTime = bloodData(:,1);%[sec]
bloodActivity = bloodData(:,2);

tacData = readmatrix(tacFile, 'FileType', 'text');

midtimeData=zeros(length(tacData(:,1)),2);

for k = 1:length(midtimeData)
    midtimeData(k,1) = (tacData(k,1) + tacData(k,2))/2;
    midtimeData(k,2) = tacData(k,2) - tacData(k,1);
end

t = midtimeData(:,1);%[sec]

tacData = tacData/1000; % Convert to kBq from Bq to match other data

readROIs = readtable(tacFile,"FileType","text");

for i=1:length(tacData)
    ROInames(i) = string(readROIs.Properties.VariableNames{i});
end

% Initialize figure
figure('Position', [100 100 1600 1000]);

% Model/Blood data plot
subplot(2, 1, 1);
hold on;

% Residual plot
subplot(2, 1, 2);
hold on;

for i = 3:length(tacData)
    TAC = tacData(:, i);
    [OutData(i), fitTAC{i}, R{i}, Cp, Cb] = estm_2TCM_irr(plasmaTime,plasmaActivity,bloodActivity,TAC,t,ROInames,i);

    % Plot Model/Blood data for current iteration
    subplot(2, 1, 1);
    plot(t/60, fitTAC{:,i}, 'LineWidth', 1.5);
    plot(t/60, tacData(:,i), 'LineWidth', 1.2);

    % Plot Residual for current iteration
    subplot(2, 1, 2);
    plot(t/60, R{i}, 'LineWidth', 1.5);

    fprintf('Fitting done for %s. \n', ROInames{i});
end

subplot(2, 1, 1);
xlabel('Time [min]');
ylabel('Counts [kBq/cc]');
title('Model estimate with TAC and blood/plasma values');
plot(interpTime, Cp, 'r-', 'LineWidth', 1.2);
plot(interpTime, Cb, 'y-', 'LineWidth', 1.2);
% legend('Cp', 'Cb', 'Model Interp', 'Model Curve', ROInames{:});
grid on;

subplot(2, 1, 2);
xlabel('Time [min]');
ylabel('Counts [kBq/cc]');
title('Residual');
grid on;

hold off;

%% Save OutData as file
% First two cols of TAC file are empty, so they get removed.
OutData(1:2)=[];

writetable(struct2table(OutData),"irr_TACdata.txt","Delimiter","\t");

%% Return Data struct
Data.fitTAC = fitTAC;
Data.R      = R;
Data.t      = t/60;
Data.fitTAC(1:2)=[];
Data.R(1:2)=[];

end