clear;
clc;
projectPath = pwd;

subjectList = dir(projectPath); % Collect files in specified directory
% Remove directory entries for folder up/down
subjectList = subjectList(~ismember({subjectList.name},{'.','..'}));
% Remove subjects with known data issues
subjectList = subjectList(~ismember({subjectList.name},{'FDG003','FDG004'}));

for i = 1:length(subjectList)
    plasmaFile = sprintf('%s/%s/%s_Plasma.smpl',projectPath,subjectList(i).name,subjectList(i).name);
    bloodFile = sprintf('%s/%s/%s_WholeBlood.smpl',projectPath,subjectList(i).name,subjectList(i).name);
    tacFile = sprintf('%s/%s/%s-nonPVE.tac',projectPath,subjectList(i).name,subjectList(i).name);

    Data{i} = run_2TCM_irr(plasmaFile,bloodFile,tacFile);

    movefile("irr_TACdata.txt",sprintf('%s_Data',subjectList(i).name))

end