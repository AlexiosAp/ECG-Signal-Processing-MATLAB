%% ECG Signal Processing & Heart Rate Extraction Pipeline
clc; clear; close all;

%% 1. GENERATE REALISTIC ECG DATA WITH NOISE
Fs = 1000;                  % Sampling Frequency (1000 Hz)
Duration = 10;              % Signal duration in seconds
t = 0:1/Fs:Duration-(1/Fs); % Time vector

% Generate clean synthetic ECG (Heart Rate ~ 75 BPM)
bpm_target = 75;
cardiac_cycle = zeros(1, Fs); 
% Define standard QRS template roughly
cardiac_cycle(200:220) = -0.2; % Q wave
cardiac_cycle(221:240) = 1.2;  % R peak
cardiac_cycle(241:260) = -0.3; % S wave
cardiac_cycle(350:450) = 0.25 * sin(pi*(0:100)/100); % T wave
cardiac_cycle(50:120) = 0.12 * sin(pi*(0:70)/70);   % P wave

% Repeat cycle to fill duration
clean_ecg = repmat(cardiac_cycle, 1, Duration);

% Add Baseline Wander (Low-frequency respiration noise, 0.5 Hz)
baseline_wander = 0.3 * sin(2 * pi * 0.5 * t);

% Add Powerline Interference (50 Hz noise)
powerline_noise = 0.25 * sin(2 * pi * 50 * t);

% Corrupted ECG Signal
corrupted_ecg = clean_ecg + baseline_wander + powerline_noise;

%% 2. SIGNAL PROCESSING PIPELINE (FILTERING)

% A. Remove Baseline Wander (High-pass filter at 1 Hz)
% Using a Butterworth filter
[b_hp, a_hp] = butter(4, 1/(Fs/2), 'high');
ecg_no_base = filtfilt(b_hp, a_hp, corrupted_ecg);

% B. Remove Powerline Interference (Notch Filter at 50 Hz)
wo = 50/(Fs/2);  
bw = wo/35; % Bandwidth factor
[b_notch, a_notch] = iirnotch(wo, bw);
filtered_ecg = filtfilt(b_notch, a_notch, ecg_no_base);

%% 3. QRS DETECTION ALGORITHM

% A. Derivative Filter (to highlight sharp R slopes)
b_der = [2, 1, 0, -1, -2] / 8;
ecg_der = filtfilt(b_der, 1, filtered_ecg);

% B. Squaring Function (to emphasize R peaks vs noise)
ecg_squared = ecg_der .^ 2;

% C. Moving Average Integration (Smoothing)
window_width = round(0.15 * Fs); % 150ms window
ecg_integrated = conv(ecg_squared, ones(1, window_width)/window_width, 'same');

% D. Peak Detection (Find R-peaks)
% Dynamic threshold based on the signal's average energy
threshold = 0.3 * max(ecg_integrated);
[peaks, locs] = findpeaks(ecg_integrated, 'MinPeakHeight', threshold, 'MinPeakDistance', 0.4*Fs);

%% 4. METRICS CALCULATION

total_beats = length(peaks);
rr_intervals = diff(locs) / Fs; % Convert samples to seconds
avg_rr = mean(rr_intervals);
computed_bpm = 60 / avg_rr;

% Display Results in Command Window
fprintf('\n=======================================\n');
fprintf('     ECG PROCESSING METRICS SUMMARY    \n');
fprintf('=======================================\n');
fprintf('Total R-Peaks Detected: %d\n', total_beats);
fprintf('Average RR-Interval:    %.3f seconds\n', avg_rr);
fprintf('Calculated Heart Rate:  %.1f BPM\n', computed_bpm);
fprintf('=======================================\n');

%% 5. VISUALIZATION (Save this for GitHub assets)
figure('Position', [100, 100, 900, 600]);

subplot(3,1,1);
plot(t, corrupted_ecg, 'r');
title('1. Raw Corrupted ECG Signal (With 50Hz Hum & Baseline Wander)');
xlabel('Time (s)'); ylabel('Voltage (mV)');
grid on;

subplot(3,1,2);
plot(t, filtered_ecg, 'b', 'LineWidth', 1);
title('2. Clean Filtered ECG Signal (After High-pass & Notch Filters)');
xlabel('Time (s)'); ylabel('Voltage (mV)');
grid on;

subplot(3,1,3);
plot(t, ecg_integrated, 'k', 'LineWidth', 1); hold on;
plot(t(locs), peaks, 'ro', 'MarkerFaceColor', 'r');
title(['3. Processed Signal & Detected R-Peaks (Extracted Heart Rate: ', num2str(computed_bpm, '%.1f'), ' BPM)']);
xlabel('Time (s)'); ylabel('Energy');
grid on;

% Auto-save plot for your GitHub README
if ~exist('assets', 'dir')
    mkdir('assets');
end
saveas(gcf, 'assets/ecg_plots.png');