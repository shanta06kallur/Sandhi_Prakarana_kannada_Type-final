# encoding: utf-8
from indic_transliteration import sanscript
from indic_transliteration.sanscript import SchemeMap, SCHEMES, transliterate
import devnagri_reader as dr
import numpy as np

# SLP1 is a one-character-per-phoneme scheme, so the allow-list must be single characters
# ('è' / 'ò' are the short e / o that indic_transliteration emits for Kannada).
swaras = list('aAiIuUfFxXeEoO') + ['è', 'ò']
vyanjanas = list('kKgGNcCjJYwWqQRtTdDnpPbBmyrlvSzshL')
others = ['H', 'M']

slp1charlist = swaras + vyanjanas + others

def remove_nonslp1_chars(word):
    newword = ''
    for char in word:
        if char in slp1charlist:
            newword = newword + char
    return newword

def get_sandhi_dataset(datafile):
    word1list = []
    word2list = []
    outputlist = []

    with open(datafile, 'r', encoding='utf-8', errors='ignore') as fp:
        tests = fp.read().splitlines()
    
    total = 0
    maxlen = 0

    for test in tests:
        #print(test)
    
        if(test.find('=>') == -1):
            continue
        inout = test.split('=>')
        words = inout[1].split('+')
    
        if(len(words) != 2):
            continue
    
        word1 = words[0].strip()
        word1 = dr.read_devnagri_text(word1)
        slp1word1 = transliterate(word1, sanscript.KANNADA, sanscript.SLP1)
        slp1word1 = remove_nonslp1_chars(slp1word1)
    
        word2 = words[1].strip()
        word2 = dr.read_devnagri_text(word2)
        slp1word2 = transliterate(word2, sanscript.KANNADA, sanscript.SLP1)
        slp1word2 = remove_nonslp1_chars(slp1word2)
    
        expected = inout[0].strip()
        expected = dr.read_devnagri_text(expected)
        slp1expected = transliterate(expected, sanscript.KANNADA, sanscript.SLP1)
        slp1expected = remove_nonslp1_chars(slp1expected)

        if slp1word1 and slp1word2 and slp1expected:
            total = total + 1
        else:
            continue

        # full words: no windowing around the boundary and no length-difference filter,
        # so the pairs match those used by the IndicBART notebook
        maxlen = max(maxlen, len(slp1expected))
        word1list.append(slp1word1)
        word2list.append(slp1word2)
        outputlist.append(slp1expected)

    print(total)
    print(maxlen)
    return word1list, word2list, outputlist

def get_xy_data(datafile):
    w1l, w2l, ol = get_sandhi_dataset(datafile)
    return w1l, w2l, ol
