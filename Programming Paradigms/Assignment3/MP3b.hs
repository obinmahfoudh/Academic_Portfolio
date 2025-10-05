module MP3b where

import Data.List (sort, group, sortOn)

{-
  Playing card definitions (feel free to add your own supporting types, so long 
  as you keep `Card`).
-}
data Suit = Hearts | Diamonds | Clubs | Spades
  deriving (Eq, Show, Enum, Bounded)

data Rank = Two | Three | Four | Five | Six | Seven | Eight | Nine | Ten
          | Jack | Queen | King | Ace
  deriving (Eq, Ord, Show, Enum, Bounded)

data Card = Card Rank Suit
  deriving (Eq, Show)





{-
  A full deck of 52 playing cards.
-}
deck :: [Card]
deck = [Card r s | r <- [Two .. Ace], s <- [Hearts .. Spades]]



{-
  Hand types. Don't change these.
-}
data Hand = HighCard  | Pair | TwoPair | ThreeOfAKind | Straight
            | Flush | FullHouse | FourOfAKind | StraightFlush | RoyalFlush
            deriving (Eq, Show, Ord)


{-
  Takes a list of 5 cards and returns the strongest hand they can be
  used to make. 

  Examples (note that your `Card` values may look different):

  hand [Card 2 H, Card 3 D, Card Ace H, Card 5 D, Card 4 S]
  => Straight

  hand [Card 2 D, Card 3 C, Card 2 C, Card 3 D, Card 2 H]
  => FullHouse
-}

ranks :: [Card] -> [Rank]
ranks = map (\(Card r _) -> r)

suits :: [Card] -> [Suit]
suits = map (\(Card _ s) -> s)

isFlush :: [Card] -> Bool
isFlush cards = all (== head s) s
  where s = suits cards

isStraight :: [Card] -> Bool
isStraight cards = normalStraight || aceStraight
  where
    sortedRanks = sort (ranks cards)
    normalStraight = and $ zipWith (\a b -> fromEnum b == fromEnum a + 1) sortedRanks (tail sortedRanks)
    aceStraight = sort sortedRanks == [Two, Three, Four, Five, Ace]

rankGroups :: [Card] -> [Int]
rankGroups cards = sortOn negate (map length (group (sort (ranks cards))))

hand :: [Card] -> Hand
hand cards
  | isStraight cards && isFlush cards && sort (ranks cards) == [Ten,Jack,Queen,King,Ace] = RoyalFlush
  | isStraight cards && isFlush cards = StraightFlush
  | rankGroups cards == [4,1] = FourOfAKind
  | rankGroups cards == [3,2] = FullHouse
  | isFlush cards = Flush
  | isStraight cards = Straight
  | rankGroups cards == [3,1,1] = ThreeOfAKind
  | rankGroups cards == [2,2,1] = TwoPair
  | rankGroups cards == [2,1,1,1] = Pair
  | otherwise = HighCard


{-
  Takes a list of 5-`Card` lists, and returns a list of tuples of type 
  `(Int, Hand)`, where each tuple indicates the number of times a certain 
  `Hand` occurs in the input list. The tuples should be sorted in decreasing 
  order of frequency.
  
  See the machine problem write-up on how to test this function with the 
  generators defined for you below.
-}
computeStats :: [[Card]] -> [(Int, Hand)]
computeStats hands =
  sortOn (negate . fst) 
    [ (length g, head g) 
    | g <- group (sort (map hand hands))
    ]
