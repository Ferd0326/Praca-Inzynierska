
% Skrypt treningowy systemu nawigacji opartej na sieci LSTM.
% Z wybranymi cechami wejściowymi najlepiej działa model oparty o nawigację
% zliczeniową gdzie sieć przewiduje przyrosty pozycji w metrach (delta_North, delta_East,
% delta_Alt) na podstawie 14 cech z czujników pokładowych symulatora X-Plane.
% Wyjście jest całkowane do pełnej trajektorii podczas inferencji otrzymują całkowite przemieszczenie.

clear; clc; close all;
warning('off', 'MATLAB:table:ModifiedAndSavedVarnames');

%% Sekcja 1 - Wczytanie i obróbka danych

% Tutaj wstaw miejsce swoich plików folder - dane/ 
% folder_glowny - walidacja
folder = 'C:\Users\erdfr\OneDrive\Documents\MATLAB\OSTATNIE PODEJSCIE\DANE';
folder_glowny = 'C:\Users\erdfr\OneDrive\Documents\MATLAB\OSTATNIE PODEJSCIE';

pliki_trening = {
    fullfile(folder, 'Data.txt');    fullfile(folder, 'Data1.txt');
    fullfile(folder, 'Data2.txt');   fullfile(folder, 'Data3.txt');
    fullfile(folder, 'Data4.txt');   fullfile(folder, 'Data5.txt');
    fullfile(folder, 'Data6.txt');   fullfile(folder, 'Data7.txt');
    fullfile(folder, 'Data8.txt');   fullfile(folder, 'Data9.txt');
    fullfile(folder, 'Data10.txt');  fullfile(folder, 'Data11.txt');
    fullfile(folder, 'Data12.txt');  fullfile(folder, 'Data13.txt');
    fullfile(folder, 'Data14.txt');  fullfile(folder, 'Data15.txt');
    fullfile(folder, 'Data16.txt');  fullfile(folder, 'Data17.txt');
    fullfile(folder, 'Data18.txt');  fullfile(folder, 'Data19.txt');
    fullfile(folder, 'Data20.txt');  fullfile(folder, 'Data21.txt');
    fullfile(folder, 'Data22.txt');  fullfile(folder, 'Data23.txt');
    fullfile(folder, 'Data24.txt');  fullfile(folder, 'Data25.txt');
    fullfile(folder, 'Data26EKWADOR.txt');  fullfile(folder, 'Data27.txt');
    fullfile(folder, 'Data28.txt');  fullfile(folder, 'Data29.txt');
    fullfile(folder, 'Data30.txt');  fullfile(folder, 'Data31JAPONIA.txt');
    fullfile(folder, 'Data32PATAGONIA.txt'); fullfile(folder, 'Data33AUSTALIA.txt');
    fullfile(folder, 'Data34PERU.txt');      fullfile(folder, 'Data35KILIMANJARO.txt');
    fullfile(folder, 'Data36BAMAKO.txt');    fullfile(folder, 'Data37.txt');
    fullfile(folder, 'Data38.txt');
    fullfile(folder, 'Data_krotkie_40.txt'); fullfile(folder, 'Data_krotkie_41.txt');
    fullfile(folder, 'Data_krotkie_42.txt'); fullfile(folder, 'Data_krotkie_43.txt');
    fullfile(folder, 'Data_krotkie_44.txt'); fullfile(folder, 'Data_krotkie_45.txt');
    fullfile(folder, 'Data_krotkie_46.txt'); fullfile(folder, 'Data_krotkie_47.txt');
    fullfile(folder, 'Data_krotkie_48.txt'); fullfile(folder, 'Data_krotkie_49.txt');
    fullfile(folder, 'Data_krotkie_50.txt'); fullfile(folder, 'Data_krotkie_51.txt');
    fullfile(folder, 'Data_krotkie_52.txt');
};

pliki_walidacja = {
    fullfile(folder_glowny, 'WALIDACJA_OSAKA.txt');
    fullfile(folder_glowny, 'WALIDACJA_RIO.txt');
    fullfile(folder_glowny, 'WALIDACJA_SEOUL.txt');
    fullfile(folder_glowny, 'WALIDACJA_ENTEBBE.txt');
    fullfile(folder_glowny, 'WALIDACJA_LONDON.txt')
};

files_num     = length(pliki_trening);
val_files_num = length(pliki_walidacja);

odciecie_poczatku = 100;
odciecie_konca    = 100;

R_ziemi = 6371000;  % [m]

zmienne_xplane = {
    'Vtrue__ktas', 'x__VVI___fpm', 'pitch___deg', 'x_roll___deg', 'hding__true', ...
    'alpha___deg', 'x_beta___deg', 'x____Q_rad_s', 'x____P_rad_s', 'x____R_rad_s', ...
    'Gload_norml', 'Gload_axial', 'Gload__side', ...
    'x__lat___deg', 'x__lon___deg', 'x__alt_ftmsl'};


% Wczytywanie i przygotowanie danych treningowych
% -----------------------------------------------
% Heading jest reprezentowany jako sin/cos, co eliminuje nieciągłość
% przy przejściu 359° -> 0°. Daje to 14 cech wejściowych zamiast 13.

disp('Wczytywanie danych treningowych...');
XTrain_raw = cell(files_num, 1);
YTrain_raw = cell(files_num, 1);

for i = 1:files_num
    opts = detectImportOptions(pliki_trening{i});
    opts.VariableNamingRule  = 'preserve';
    opts.SelectedVariableNames = zmienne_xplane;
    data = readtable(pliki_trening{i}, opts);
    if width(data) > 16; data(:, 17:end) = []; end

    data_matrix = table2array(data);
    data_matrix = fillmissing(data_matrix, 'linear', 1);
    data_matrix = fillmissing(data_matrix, 'nearest', 1);

    if size(data_matrix, 1) > (odciecie_poczatku + odciecie_konca + 50)
        data_matrix = data_matrix(odciecie_poczatku+1 : end-odciecie_konca, :);
    end

    % Data augmentation przez wstrzyknięcie szumu sensorycznego
    % Idea: sieć trenowana na danych idealnych (symulator bez zakłóceń) jest
    % nadmiernie wrażliwa na wysokoczęstotliwościowe wahania rzeczywistych
    % czujników. Dodanie szumu o amplitudzie odpowiadającej specyfikacjom
    % rzeczywistych sensorów IMU zmusza sieć do budowania reprezentacji
    % odpornych na te zakłócenia. Wartości σ dobrano eksperymentalnie.
    % Szum na headingu dodajemy PRZED transformacją sind/cosd, żeby zachować
    % geometryczną spójność obu składowych.
    % Wyjścia sieci (współrzędne GPS) pozostają nienaruszone — sieć ma się
    % nauczyć wyciągać czystą prawdę z zaszumionych sygnałów.

    N = size(data_matrix, 1);

    data_matrix(:, 1)    = data_matrix(:, 1)    + 0.5  * randn(N, 1);   % Vtrue [ktas]
    data_matrix(:, 2)    = data_matrix(:, 2)    + 30   * randn(N, 1);   % VVI [fpm]
    data_matrix(:, 3:4)  = data_matrix(:, 3:4)  + 0.1  * randn(N, 2);  % pitch, roll [deg]
    data_matrix(:, 5)    = data_matrix(:, 5)    + 0.8  * randn(N, 1);   % heading [deg]
    data_matrix(:, 6:7)  = data_matrix(:, 6:7)  + 0.3  * randn(N, 2);  % alpha, beta [deg]
    data_matrix(:, 8:10) = data_matrix(:, 8:10) + 0.005 * randn(N, 3); % P, Q, R [rad/s]
    data_matrix(:, 11:13)= data_matrix(:, 11:13)+ 0.02 * randn(N, 3);  % G-load [G]

    hdg_deg = data_matrix(:, 5);
    X_raw = [data_matrix(:, 1:4), sind(hdg_deg), cosd(hdg_deg), data_matrix(:, 6:13)]';

    lat_deg = data_matrix(:, 14);
    lon_deg = data_matrix(:, 15);
    alt_ft  = data_matrix(:, 16);

    delta_North_m = R_ziemi .* deg2rad(diff(lat_deg));
    delta_East_m  = R_ziemi .* deg2rad(diff(lon_deg)) .* cosd(lat_deg(1:end-1));
    delta_Alt_m   = diff(alt_ft) .* 0.3048;

    XTrain_raw{i} = X_raw(:, 1:end-1);
    YTrain_raw{i} = [delta_North_m, delta_East_m, delta_Alt_m]';
end


% Standaryzacja Z-score
% ----------------------
% Parametry normalizacji wyznaczane są globalnie z całego zbioru treningowego
% i zapisywane razem z modelem — muszą być identyczne podczas inferencji.
% Sin/cos headingu mają zakres [-1, 1] i symetryczny rozkład wokół 0,
% więc ich mu=0, sigma=1.
% Dodatkowo ustawiono na twardo średnią wyjść po to żeby uniknąć biasu pozycji (sieć prawdopodobniej wybierała by np kierunek północny) w
% przypadku nierównomiernego zbioru danych

disp('Standaryzacja...');
XTrain_all = cat(2, XTrain_raw{:});
YTrain_all = cat(2, YTrain_raw{:});

mu_X  = mean(XTrain_all, 2);
sig_X = std(XTrain_all, 0, 2);
sig_X(sig_X == 0) = 1;
mu_X(5:6)  = 0;
sig_X(5:6) = 1;

mu_Y  = [0; 0; 0];
sig_Y = std(YTrain_all, 0, 2);
sig_Y(sig_Y == 0) = 1;

XTrain_norm = cell(files_num, 1);
YTrain_norm = cell(files_num, 1);
for i = 1:files_num
    XTrain_norm{i} = (XTrain_raw{i} - mu_X) ./ sig_X;
    YTrain_norm{i} = (YTrain_raw{i} - mu_Y) ./ sig_Y;
end
XTrain_norm_all = cat(2, XTrain_norm{:});

% Histogram pomocniczy do weryfikacji normalizacji (w tym przypadku użyto cechy pierwszej czyli VTAS)
figure('Color', 'w', 'Position', [100 100 900 400]);
subplot(1, 2, 1);
histogram(XTrain_all(1,:), 50, 'FaceColor', [0.2 0.4 0.8], 'EdgeColor', 'none', ...
    'Normalization', 'probability');
xlabel('Vtrue [ktas]'); ylabel('Prawdopodobieństwo');
title('Przed standaryzacją', 'FontWeight', 'normal'); grid on;

subplot(1, 2, 2);
histogram(XTrain_norm_all(1,:), 50, 'FaceColor', [0.2 0.7 0.3], 'EdgeColor', 'none', ...
    'Normalization', 'probability');
xlim([-3 3]);
xlabel('Vtrue [j. znorm.]'); ylabel('Prawdopodobieństwo');
title('Po standaryzacji', 'FontWeight', 'normal'); grid on;
sgtitle('Standaryzacja Z-score — prędkość TAS');


% Sliding window
% ---------------
% Sieć LSTM przetwarza sekwencje o stałej długości. Okno 500 kroków
% odpowiada 25 sekundom lotu przy 20 Hz. Okna się nakładają tworząc
% "sztuczne" dodatkowe sekwencje w których sieć widzi manewr z różnych
% pozycji startowych (przesunięte w czasie)

disp('Tworzenie okien przesuwnych...');
window_size = 500;
step_size   = 200;

XTrain_win = {};
YTrain_win = {};
for i = 1:files_num
    T_seq = size(XTrain_norm{i}, 2);
    for j = 1 : step_size : (T_seq - window_size + 1)
        XTrain_win{end+1, 1} = XTrain_norm{i}(:, j : j + window_size - 1);
        YTrain_win{end+1, 1} = YTrain_norm{i}(:, j : j + window_size - 1);
    end
end


% Dane walidacyjne — bez szumu
% -----------------------------
% Walidacja odbywa się na czystych danych, żeby metryki odzwierciedlały
% rzeczywistą zdolność sieci do uogólniania, a nie jej odporność na szum.

disp('Wczytywanie danych walidacyjnych...');
XVal_win = {};
YVal_win = {};
for v = 1:val_files_num
    opts_val = detectImportOptions(pliki_walidacja{v});
    opts_val.VariableNamingRule    = 'preserve';
    opts_val.SelectedVariableNames = zmienne_xplane;
    dane_val = readtable(pliki_walidacja{v}, opts_val);
    if width(dane_val) > 16; dane_val(:, 17:end) = []; end

    matrix_val = table2array(dane_val);
    matrix_val = fillmissing(matrix_val, 'linear', 1);
    matrix_val = fillmissing(matrix_val, 'nearest', 1);
    if size(matrix_val, 1) > (odciecie_poczatku + odciecie_konca + 50)
        matrix_val = matrix_val(odciecie_poczatku+1 : end-odciecie_konca, :);
    end

    hdg_deg_val = matrix_val(:, 5);
    X_val_raw = [matrix_val(:, 1:4), sind(hdg_deg_val), cosd(hdg_deg_val), matrix_val(:, 6:13)]';

    lat_val = matrix_val(:, 14);
    lon_val = matrix_val(:, 15);
    alt_val = matrix_val(:, 16);

    delta_N_val = R_ziemi .* deg2rad(diff(lat_val));
    delta_E_val = R_ziemi .* deg2rad(diff(lon_val)) .* cosd(lat_val(1:end-1));
    delta_A_val = diff(alt_val) .* 0.3048;

    XVal_norm_v = (X_val_raw(:, 1:end-1) - mu_X) ./ sig_X;
    YVal_norm_v = ([delta_N_val, delta_E_val, delta_A_val]' - mu_Y) ./ sig_Y;

    T_seq_val = size(XVal_norm_v, 2);
    for j = 1 : step_size : (T_seq_val - window_size + 1)
        XVal_win{end+1, 1} = XVal_norm_v(:, j : j + window_size - 1);
        YVal_win{end+1, 1} = YVal_norm_v(:, j : j + window_size - 1);
    end
end

%% Sekcja 2 - Konstrukcja architektury oraz hiperparametrów procesu uczenia

% Architektura sieci
% -------------------
% Dwie warstwy LSTM ze stopniowo malejącą liczbą neuronów (256 -> 128).
% Dropout 5% po każdej warstwie — wystarczający do regularyzacji bez
% nadmiernego spowolnienia uczenia. Warstwa FC redukuje do 3 wyjść (N, E, Alt).

disp('Budowanie modelu LSTM...');
numFeatures    = 14;
numResponses   = 3;
numHiddenUnits1 = 256;
numHiddenUnits2 = 128;

layers = [
    sequenceInputLayer(numFeatures,'Name', 'wejscie')
    lstmLayer(numHiddenUnits1, 'OutputMode', 'sequence', 'Name', 'lstm1')
    dropoutLayer(0.05, 'Name', 'drop1')
    lstmLayer(numHiddenUnits2, 'OutputMode', 'sequence', 'Name', 'lstm2')
    dropoutLayer(0.05,'Name', 'drop2')
    fullyConnectedLayer(numResponses, 'Name', 'wyjscie')
    regressionLayer('Name', 'regresja')
];

% Trening
% --------
% Learning rate piecewise: co 10 epok mnożnik 0.3, co wymusza wstępne szybkie
% zbieżenie a potem fine-tuning z mniejszym krokiem.
% GradientThreshold=2 zapobiega eksplodującym gradientom charakterystycznym
% dla głębokich LSTM.
% OutputNetwork='best-validation' — zapisujemy epokę z najniższym błędem
% walidacyjnym, nie ostatnią.

disp('Trening...');
options = trainingOptions('adam', ...
    'MaxEpochs',            50, ...
    'MiniBatchSize',        100, ...
    'InitialLearnRate',     0.005, ...
    'LearnRateSchedule',    'piecewise', ...
    'LearnRateDropPeriod',  10, ...
    'LearnRateDropFactor',  0.3, ...
    'GradientThreshold',    2, ...
    'SequenceLength',       window_size, ...
    'ValidationData',       {XVal_win, YVal_win}, ...
    'ValidationFrequency',  10, ...
    'ValidationPatience',   30, ...
    'Shuffle',              'every-epoch', ...
    'Plots',                'training-progress', ...
    'Verbose',              0, ...
    'ExecutionEnvironment', 'gpu', ...
    'L2Regularization',     0.0001, ...
    'OutputNetwork',        'best-validation');

[net, info] = trainNetwork(XTrain_win, YTrain_win, layers, options);


% Zapis modelu
folder_modele = fullfile(folder_glowny, 'Zapisane_Modele_LSTM');
if ~exist(folder_modele, 'dir'); mkdir(folder_modele); end

pytanie = questdlg('Czy zapisać ten model?', 'Zapis modelu', 'Tak', 'Nie', 'Tak');
if strcmp(pytanie, 'Tak')
    domyslna_nazwa = ['Model_LSTM_', char(datetime('now', 'Format', 'yyyy_MM_dd_HH_mm'))];
    odp = inputdlg({'Nazwa pliku (bez .mat):'}, 'Zapis', [1 60], {domyslna_nazwa});
    if ~isempty(odp)
        nazwa_pliku = [odp{1}, '.mat'];
        save(fullfile(folder_modele, nazwa_pliku), ...
            'net', 'info', 'mu_X', 'sig_X', 'mu_Y', 'sig_Y', ...
            'options', 'layers', 'numFeatures');
        fprintf('Model zapisany: %s\n', nazwa_pliku);
    end
end
