module IMP where

import Control.Monad.Trans.State
import Parser

newtype Program = Program [Stmt]
                  deriving (Show, Eq)

data Stmt = Assign String Expr 
          | If Expr Program Program 
          | While Expr Program
          deriving (Show, Eq)

data Expr = Lit Int 
          | Var String 
          | Bin String Expr Expr
          deriving (Show, Eq)

program :: Parser Program
program = do
  stmts <- oneOrMore (do
    s <- stmt
    symbol ";"
    return s)
  return $ Program stmts


stmt :: Parser Stmt
stmt = assignStmt <|> ifStmt <|> whileStmt

assignStmt :: Parser Stmt
assignStmt = do
  var <- identifier
  symbol "="
  e <- expr
  return $ Assign var e

ifStmt :: Parser Stmt
ifStmt = do
  symbol "if"
  cond <- expr
  symbol "then"
  Program thenBranch <- program
  symbol "else"
  Program elseBranch <- program
  symbol "end"
  return $ If cond (Program thenBranch) (Program elseBranch)

whileStmt :: Parser Stmt
whileStmt = do
  symbol "while"
  cond <- expr
  symbol "do"
  Program body <- program
  symbol "end"
  return $ While cond (Program body)



expr :: Parser Expr
expr = do
  t <- term
  rest t
  where
    rest left = (do
      op <- oneOf ["+", "*", "<", ">", "==", "!="]
      right <- expr
      return $ Bin op left right) <|> return left

term :: Parser Expr
term = (Lit <$> int)
   <|> (Var <$> identifier)


type Env = [(String, Int)]

eval :: Program -> Env -> Env
eval (Program stmts) env = foldl evalStmt env stmts

evalStmt :: Env -> Stmt -> Env
evalStmt env (Assign v e) =
  let val = evalExpr e env
      env' = filter ((/= v) . fst) env
  in (v, val) : env'

evalStmt env (If cond thenP elseP) =
  if evalExpr cond env /= 0
    then eval thenP env
    else eval elseP env

evalStmt env (While cond body) =
  if evalExpr cond env == 0
    then env
    else evalStmt (eval body env) (While cond body)


evalExpr :: Expr -> Env -> Int
evalExpr (Lit n) _ = n
evalExpr (Var v) env = case lookup v env of
  Just n -> n
  Nothing -> 0

evalExpr (Bin op e1 e2) env =
  let x = evalExpr e1 env
      y = evalExpr e2 env
  in case op of
    "+"  -> x + y
    "*"  -> x * y
    "<"  -> if x < y then 1 else 0
    ">"  -> if x > y then 1 else 0
    "==" -> if x == y then 1 else 0
    "!=" -> if x /= y then 1 else 0
    _    -> 0


parseEval :: String -> Env -> Either String Env
parseEval s env = case parse program s of
  Left err -> Left (show err)
  Right (p, _) -> Right (eval p env)


