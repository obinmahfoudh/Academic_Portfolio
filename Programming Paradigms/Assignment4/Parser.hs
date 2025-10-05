module Parser where

import Prelude hiding (fail)
import Data.Char
import Data.List
import Control.Monad.Trans.State

type Parser a = StateT String (Either String) a

parse = runStateT

fail :: String -> Parser a
fail s = StateT $ \_ -> Left s

char :: Parser Char
char = StateT $ \s -> case s of ""     -> Left "Unexpected end of input"
                                (c:cs) -> Right (c, cs)

sat :: (Char -> Bool) -> Parser Char
sat p = do
  c <- char
  if p c then return c
         else fail $ "Unexpected character: " ++ [c]

string :: String -> Parser String
string ""     = return ""
string (x:xs) = do
  sat (== x)
  string xs
  return (x:xs)

infixr 2 <|>
(<|>) :: Parser a -> Parser a -> Parser a
p <|> q = StateT $ \s ->
  case runStateT p s of
    Left _  -> runStateT q s
    result  -> result

oneOrMore :: Parser a -> Parser [a]
oneOrMore p = do
  x <- p
  xs <- zeroOrMore p
  return (x:xs)

zeroOrMore :: Parser a -> Parser [a]
zeroOrMore p = oneOrMore p <|> return []

int :: Parser Int
int = do
  digits <- oneOrMore (sat isDigit)
  return (read digits)

space :: Parser ()
space = do
  _ <- zeroOrMore (sat isSpace)
  return ()

token :: Parser a -> Parser a
token p = do
  space
  x <- p
  space
  return x


symbol :: String -> Parser String
symbol s = token (string s)

oneOf :: [String] -> Parser String
oneOf [] = fail "Expected one of: "
oneOf strs = foldr (<|>) failAll (map trySymbol strs)
  where
    trySymbol s = symbol s
    failAll = fail $ "Expected one of: " ++ joinWithComma strs

    joinWithComma :: [String] -> String
    joinWithComma []     = ""
    joinWithComma [x]    = x
    joinWithComma (x:xs) = x ++ "," ++ joinWithComma xs

identifier :: Parser String
identifier = token $ do
  first <- sat isLetter
  rest  <- zeroOrMore (sat isAlphaNum)
  return (first:rest)


