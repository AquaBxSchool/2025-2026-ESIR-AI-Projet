dataset=ParaCrawl/v9 # trop de données
dataset=OpenSubtitles/v2024 # data pas propre
dataset=CCAligned/v1

# https://opus.nlpl.eu/results/en&fr/corpus-result-table


if [ ! -f dataset/en-fr.tmx ]; then
    echo "downloading"
    wget https://object.pouta.csc.fi/OPUS-$dataset/moses/en-fr.txt.zip -P dataset
    echo "unzipping"
    unzip dataset/en-fr.txt.zip -d dataset
fi